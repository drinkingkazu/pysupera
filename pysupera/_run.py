"""
CLI entry point for the nusupera partitioning workflow.

After installation (``pip install -e .``) this is available as a shell
command:

    run_pysupera io.input_path=/data/in.h5 io.output_path=/data/out.h5
    run_pysupera checker=cpu_multi checker.n_jobs=8
    run_pysupera distance_threshold=3.0 conditions.touching_le_scatter=false

JAXTPC visibility filtering
---------------------------
Pass two extra flags to restrict each particle's point cloud to only the
energy-deposit segments that were visible in the JAXTPC readout simulation
(i.e. segments whose ionisation group was reconstructed above threshold).
All particle-level metadata (PDG, track IDs, interaction type, etc.) still
comes from the EDepSim file:

    run_pysupera \\
        io.input_path=/data/edepsim.h5 \\
        io.output_path=/data/out.h5 \\
        reader.jaxtpc_seg_path=/data/sim_seg_0000.h5 \\
        reader.jaxtpc_inst_path=/data/sim_inst_0000.h5

Multi-run example (Hydra sweep):

    run_pysupera --multirun \\
        checker=gpu,bulk_gpu,numba \\
        distance_threshold=3.0,5.0,7.0

The working directory is NOT changed (``hydra.run.dir=.``) so relative paths
in ``io.*`` resolve against the directory where you invoke the script.
See ``conf/config.yaml`` for all available options.
"""

import os as _os
import hydra
from omegaconf import DictConfig

_CONF_DIR = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "conf")


class _NullCtx:
    """No-op context manager used when voxmap writing is disabled."""
    def __enter__(self): return self
    def __exit__(self, *_): pass
    def append_event(self, *_): pass



def _rows_by_input_id(particles):
    """
    Every input point's first six columns, keyed the way the voxmap names it.

    The voxelizer records a particle's reader-supplied ``deposit_id`` when
    every non-empty particle carries one (deposit mode: the seg-file deposit
    index), and the ``PointFeature.id`` column otherwise (hit mode).  The
    same rule is applied here, so a particle's voxmap ids index these rows.
    """
    import numpy as np
    from pysupera.utils import PointFeature
    live = [p for p in particles if len(p.point_cloud)]
    if not live:
        return np.zeros((0, 6), dtype=np.float32)
    deps = [getattr(p, "deposit_id", None) for p in live]
    if all(d is not None and len(d) == len(p.point_cloud)
           for d, p in zip(deps, live)):
        ids = np.concatenate(deps).astype(np.int64)
    else:
        ids = np.concatenate([p.point_cloud[:, PointFeature.id]
                              for p in live]).astype(np.int64)
    rows = np.zeros((int(ids.max()) + 1, 6), dtype=np.float32)
    rows[ids] = np.concatenate([p.point_cloud[:, :6] for p in live])
    return rows


def _events(store, issues, max_events=-1):
    """
    ``(input index, particles)`` of each input event read, in order.  An event
    the JAXTPC files have no entry for (the simulation skipped it) is left
    out and recorded in *issues* (``NO_JAXTPC_ENTRY``, for the whole file:
    it has no row).  *max_events* >= 0 reads only that many inputs.

    If no event has an entry although the JAXTPC files hold some, the files
    do not go with the inputs: that raises.
    """
    from pysupera.issues import Issue
    from pysupera.readers.format_jaxtpc import MissingEntry
    n = len(store) if max_events < 0 else min(max_events, len(store))
    n_read, with_entries = 0, 0
    for i in range(n):
        try:
            particles = store[i]
        except MissingEntry as e:
            with_entries = max(with_entries, getattr(e, 'n_file_entries', 0))
            issues.record(Issue.NO_JAXTPC_ENTRY, f"{e}; left out")
            print(f"[run] input event {i}: no JAXTPC entry (skipped by the "
                  f"simulation); left out")
            continue
        n_read += 1
        yield i, particles
    if n and not n_read and with_entries:
        raise ValueError(
            f"none of the {n} input event(s) has an entry in the JAXTPC files, "
            f"which hold {with_entries} entries: the JAXTPC files are not the "
            f"ones made from these inputs")


def _wholly_outside_window(hit_stats):
    """
    Whether every deposit of an event arrived outside the readout window.

    *hit_stats* is the reader's ``last_hit_stats`` for the event (``None``
    outside hit mode).  True only when there were deposits to miss: an event
    with none is the configuration problem the empty-image guard exists for.
    """
    hs = hit_stats or {}
    n_dep = int(hs.get('n_deposits', 0) or 0)
    n_out = (int(hs.get('n_before_window', 0) or 0)
             + int(hs.get('n_after_window', 0) or 0))
    return n_dep > 0 and n_out >= n_dep


@hydra.main(config_path=_CONF_DIR, config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    """Partition all events in the input file and write results."""
    import time
    import numpy as np
    from collections import defaultdict
    from pysupera.io_v3 import open_writer_v3
    from pysupera.provenance import (build_group_owners, remap_owners, le_flags,
                                     attach_truth_clouds)
    from pysupera.hit_labels import build_hit_labels, check_pixel_labels
    from pysupera.readers.format_jaxtpc import TRUTH_COLUMNS
    from pysupera.readers.pixel_hits import describe_measured_drift
    from pysupera.io import open_voxmap_writer
    from pysupera.partitioner import ParticlePartitioner
    from pysupera.merge import (merge_em_showers, find_split_pieces,
                                relabel_split_pieces, attach_split_pieces,
                                find_buried_deltas, merge_buried_deltas,
                                find_absorbed_deltas, relabel_absorbed_deltas)
    from pysupera.kinematics import step_particles, instance_kinematics, set_creation_times
    from pysupera.config import build_conditions, build_preprocessor, build_merge_processor, build_voxelizer, build_reader, configure
    from pysupera.preproc import _voxelize_point_cloud
    from pysupera.utils import (resolve_orphans, validate_interaction_ids,
                                validate_ancestor_ids,
                                select_traceable_instances)
    from pysupera.layout import build_layout, snapshot_groups, fragment_le

    configure(cfg)  # set module-level defaults (e.g. min_pc_size) before any Particle is created

    merge_processor = build_merge_processor(cfg)  # None when merge_duplicates: false
    voxelizer       = build_voxelizer(cfg)         # None when voxelize.enabled: false
    preprocessor    = build_preprocessor(cfg)      # None when defragment: false
    _check_group_owner = bool(cfg.get('check_group_ownership', True))
    # A group straddling a defragmentation split is exceptional for truth
    # deposits and routine for detected hits, so hit mode settles it by
    # majority instead of by whichever particle was seen first.
    _hit_points = str(cfg.reader.get('point_source', 'deposits')) == 'hits'
    # min_pc_size is a voxel count, and its default was chosen for a cloud of
    # Geant4 deposits.  A pixel sensor image puts the same particle in some
    # 14 voxels instead of 1, so the truth-tuned value labels almost nothing
    # low-energy.  Cheap to say, expensive to discover in a plot.
    if _hit_points and 0 < int(cfg.particle.get('min_pc_size', -1)) <= 5:
        print(f"[run] WARNING: particle.min_pc_size="
              f"{int(cfg.particle.min_pc_size)} with point_source=hits.  That "
              f"is a voxel count tuned for truth deposits, where a particle "
              f"fills one or two cells; a pixel image fills many more, so "
              f"almost nothing will be classified kLEScatter.  "
              f"preset=cubic_pixel_hits sets a hit-mode value.")
    _owner_resolve = 'majority' if _hit_points else 'first'
    # What a stored point is.  With JAXTPC input, points/flat holds the true
    # energy deposits behind the hits -- every segment whose JAXTPC group
    # left hits, given to the particle owning that group -- and store picks
    # voxels (on particle.voxelize.voxel_size / origin, the default) or the
    # segments themselves (points).  The hits stay in the JAXTPC hits file,
    # labelled per hit in hit_labels.  Without JAXTPC the cloud is the
    # deposits the partitioning ran on, voxelized or (points) not.
    _store = str((cfg.particle.get('voxelize', {}) or {}).get('store', 'voxels'))
    if _store not in ('voxels', 'points'):
        raise ValueError(f"particle.voxelize.store must be 'voxels' or "
                         f"'points', got {_store!r}")
    _jaxtpc = (bool(cfg.reader.get('jaxtpc_seg_path', None))
               and bool(cfg.reader.get('jaxtpc_inst_path', None)))
    _store_points = voxelizer is not None and _store == 'points' and not _jaxtpc
    _vx = cfg.particle.get('voxelize', {}) or {}
    _tv = _vx.get('voxel_size', 3)
    _truth_voxel = (None if _store == 'points'
                    else [float(v) for v in _tv] if hasattr(_tv, '__iter__')
                    else float(_tv))
    _vo = _vx.get('origin', None)
    _truth_origin = None if _vo is None else [float(v) for v in _vo]
    _owner_report: dict = {}
    _straddle_total = 0
    _pixel_geom_report = None

    def _n_groups_of(_store):
        """
        Total groups in the event just read.

        The reader counts them from group_to_track, which is the space the
        volume offsets are built in.  Falling back to the highest group any
        point references only agrees when the last volume's last group was
        hit, and silently truncates the owner table when it was not.
        """
        _n = getattr(_store, 'last_n_groups', None)
        if _n:
            return int(_n)
        _m = getattr(_store, 'last_deposit_to_group', None)
        return 0 if _m is None or not len(_m) else int(_m.max()) + 1

    _write_voxmap = (voxelizer is not None
                     and bool(cfg.particle.voxelize.get('store_mapping', False)))

    _vox_info = (f"enabled (voxel_size={cfg.particle.voxelize.voxel_size})"
                 if voxelizer is not None else "disabled")
    print(f"[run] checker         : {cfg.checker.name}")
    print(f"[run] distance        : {cfg.distance_threshold}")
    print(f"[run] merge_duplicates: {'enabled' if merge_processor is not None else 'disabled'}")
    print(f"[run] voxelize        : {_vox_info}")
    print(f"[run] preprocessor    : {cfg.particle.get('preprocessor', {}).get('name', 'scipy') if cfg.particle.get('defragment', False) else 'disabled'}")
    print(f"[run] drop_le_scatter : {bool(cfg.get('drop_le_scatter', False))}")
    print(f"[run] allow_empty_image: {bool(cfg.get('allow_empty_image', False))}")
    print(f"[run] check_interaction_id: {bool(cfg.get('check_interaction_id', True))}")
    print(f"[run] check_ancestor_id     : {bool(cfg.get('check_ancestor_id', True))}")
    print(f"[run] instance_output : {str(cfg.get('instance_output', 'traceable')).lower()}")
    print(f"[run] repack          : {bool((cfg.get('repack', {}) or {}).get('enabled', False))}")
    from pysupera.config import reader_inputs
    _inputs = reader_inputs(cfg)
    if len(_inputs) == 1:
        print(f"[run] input           : {_inputs[0]['edepsim']}")
    else:
        print(f"[run] inputs          : {len(_inputs)} EDepSim files, one output")
        for _d in _inputs:
            print(f"[run]   input         : {_d['edepsim']}")
    print(f"[run] output          : {cfg.io.output_path}")
    _jaxtpc_seg  = sorted({_d['jaxtpc_step'] for _d in _inputs} - {""})
    _jaxtpc_inst = sorted({_d['jaxtpc_hits'] for _d in _inputs} - {""})
    if _jaxtpc_seg and _jaxtpc_inst:
        print(f"[run] jaxtpc mode     : visibility-filtered")
        for _p in _jaxtpc_seg:
            print(f"[run]   seg           : {_p}")
        for _p in _jaxtpc_inst:
            print(f"[run]   inst          : {_p}")
    else:
        print(f"[run] jaxtpc mode     : disabled (all EDepSim segments used)")
    if _write_voxmap:
        from pysupera.io import voxmap_path
        print(f"[run] voxmap        : {voxmap_path(cfg.io.output_path)}")

    conditions = build_conditions(cfg)

    # ── Accumulators (always collected; printed only when report=True) ──────
    profile: dict = defaultdict(float)   # stage name → cumulative wall-clock s
    stats:   dict = {
        'n_particles_in': [],   # int  : total particles entering partitioner
        'n_nonzero_pc':   [],   # int  : particles with at least one point
        'pc_size_min':    [],   # int  : smallest non-zero PC in event
        'pc_size_max':    [],   # int  : largest non-zero PC in event
        'pc_size_mean':   [],   # float: mean non-zero PC size in event
        'n_partitions':   [],   # int: final partition count after partition_combined
        'n_buried_deltas': [], # int: delta-ray fragments merged into their track
        'n_absorbed_deltas': [], # int: LE delta rays in their track, written as kDelta
    }
    # JAXTPC visibility counts; stays empty unless the reader supplies them.
    mask_stats: dict = defaultdict(list)
    # Detected-hit counts; only populated when reader.point_source=hits.
    hit_stats: dict = defaultdict(list)
    # Truth-cloud counts; only populated when the truth cloud is written.
    truth_stats: dict = defaultdict(list)
    # Hit-label counts; only populated with JAXTPC input.
    label_stats: dict = defaultdict(list)
    n_events = 0

    _max_events = int(cfg.get("max_events", -1))
    _show_progress = bool(cfg.get("progress", True))

    # Empty-image policy: halt by default, warn once when explicitly allowed.
    _allow_empty_image = bool(cfg.get("allow_empty_image", False))
    _warned_empty_image = False
    # Events written empty because no deposit reached the readout window.
    n_out_of_window_events = 0

    # Interaction-ID validation: raise by default, warn once when relaxed.
    _check_int_id = bool(cfg.get("check_interaction_id", True))
    _warned_int_id = False
    _check_ancestor_id = bool(cfg.get("check_ancestor_id", True))
    _warned_ancestor_id = False

    _instance_output = str(cfg.get("instance_output", "traceable")).lower()
    if _instance_output not in ("all", "traceable"):
        raise ValueError(
            f"instance_output must be 'all' or 'traceable', "
            f"got {_instance_output!r}"
        )

    with build_reader(cfg) as store:
        # Per written event: which input it came from and, with a dprod
        # production's inputs, its event id (see pysupera.identity).
        from pysupera.identity import EventSources
        _sources = EventSources(_inputs)
        if _sources.has_ids:
            print("[run] event ids       : from the inputs' /dprod/events")
        # Which readout the inst file describes.  Nothing downstream branches
        # on it -- visibility is a property of a group, not of the geometry --
        # but a pixel run silently reported as wire is the kind of thing that
        # is only noticed three plots later.
        _readout = getattr(store, 'readout_type', None)
        if _readout:
            print(f"[run]   readout       : {_readout}")
        _psrc = getattr(store, 'point_source', None)
        if _psrc:
            print(f"[run]   point source  : {_psrc}"
                  + (f"  (x from {cfg.reader.get('hit_x_from', 'nominal')}, "
                     f"energy {cfg.reader.get('hit_energy', 'charge')}, "
                     f"charge >= {cfg.reader.get('hit_charge_threshold', 0)} ADC)"
                     if _psrc == 'hits' else ""))

        _n_available = len(store)
        _n_to_process = _n_available if _max_events < 0 else min(_max_events, _n_available)
        print(f"[run] {_n_available} events in input file, processing {_n_to_process}")

        _drop_le_scatter = bool(cfg.get('drop_le_scatter', False))
        _delta_standoff = float(cfg.get('delta_min_standoff', 0) or 0)
        from pysupera.config import _classify_voxel_size
        _delta_voxel = _classify_voxel_size(cfg)
        if _delta_standoff > 0:
            print(f"[run] delta rays    : merged into their track unless "
                  f"{_delta_standoff:g} mm or more from it")
        # Used by drop_le_scatter output filtering.
        from pysupera.utils import SemanticType as _ST
        _le_type = _ST.kLEScatter
        _is_le = lambda p: p.sem_type == _le_type

        _layout_kind = str(cfg.io.get('layout', 'points'))
        if _layout_kind not in ('points', 'label'):
            raise ValueError(f"io.layout must be 'points' or 'label', got {_layout_kind!r}")
        if _layout_kind == 'label':
            from pysupera.io_v3 import LabelWriter
            open_writer_v3 = LabelWriter
        with open_writer_v3(cfg.io.output_path,
                            compression=cfg.io.compression,
                            compression_opts=cfg.io.compression_opts,
                            points=dict(cfg.io.get('points', {}) or {}),
                            columns=(TRUTH_COLUMNS if _jaxtpc else None)) as writer, \
             (open_voxmap_writer(cfg.io.output_path,
                                 compression=cfg.io.compression,
                                 compression_opts=cfg.io.compression_opts)
              if _write_voxmap else _NullCtx()) as vox_writer:

            # What produced this file, so a reader does not have to infer it.
            writer.set_meta({
                'point_source': cfg.reader.get('point_source', 'deposits'),
                'hit_x_from':   cfg.reader.get('hit_x_from', None) if _hit_points else None,
                'hit_energy':   cfg.reader.get('hit_energy', None) if _hit_points else None,
                'readout_type': _readout,
                # Which steps an instance's first_* / last_* may come from:
                # 'visible' (seen by the readout) or 'all'.
                'kinematics_steps': getattr(store, 'kinematics_steps', None),
                # What a points/flat row is: a voxel of this size, or a
                # deposit (store=points).
                'store': _store,
                'voxel_size': _truth_voxel,
                # Precision of the energy column: null means exact.
                'energy_mantissa_bits': (cfg.io.get('points', {}) or {}).get(
                    'energy_mantissa_bits', None),
            })

            # What the run noticed but did not stop for, written to issues/.
            from pysupera.issues import Issue, IssueLog
            from pysupera.readers.format_edepsim_h5 import (
                PRIMARY_CHECK_TEXT)
            _issues = IssueLog()
            _no_primary_table_noted = False

            from tqdm import tqdm
            _bar = tqdm(
                total=_n_to_process,
                desc="[run] events",
                unit="ev",
                disable=not _show_progress,
                dynamic_ncols=True,
            )

            for _in_idx, particles in _events(store, _issues, _max_events):
                event_idx = n_events          # the event's row in the output
                n_events += 1
                _ev_t: dict = {}   # per-event stage timings (seconds)

                # ── Primaries: the primary table against parent -1 ─────────
                # The reader took kPrimary from the table; a disagreement
                # with parent_track_id == -1 is recorded, one row per track.
                _pchk = getattr(store, 'last_primary_check', False)
                if _pchk is None and not _no_primary_table_noted:
                    _issues.record(Issue.NO_PRIMARY_TABLE,
                                   "the input has no primary table; "
                                   "parent_track_id == -1 taken instead")
                    _no_primary_table_noted = True
                elif _pchk:
                    for _key, _tids in _pchk.items():
                        for _t in _tids:
                            _issues.record(
                                Issue.PRIMARY_TABLE_MISMATCH,
                                f"track {int(_t)} {PRIMARY_CHECK_TEXT[_key]}",
                                event=event_idx, geant4_trackid=int(_t))

                # ── JAXTPC visibility counts ────────────────────────────────
                # Already computed by the reader from data it had in hand, so
                # collecting them costs nothing; only the printing is gated.
                if _pixel_geom_report is None:
                    _pixel_geom_report = getattr(
                        store, 'pixel_geometry_report', None)
                    # The geometry that turned each hit's (py, pz, tick) into
                    # (x, y, z), so a viewer can place the hits exactly as the
                    # reader did -- the inferred x included.
                    _geoms = getattr(store, 'pixel_geometry', None)
                    if _geoms:
                        import json as _json
                        from dataclasses import asdict as _asdict
                        writer.set_meta({'pixel_geometry': _json.dumps(
                            [dict(_asdict(g), x_anode_mm=g.x_anode_mm,
                                  mm_per_tick=g.mm_per_tick) for g in _geoms])})
                _hs = getattr(store, 'last_hit_stats', None)
                if _hs:
                    for _k, _v in _hs.items():
                        hit_stats[_k].append(_v)
                _ms = getattr(store, 'last_mask_stats', None)
                if _ms:
                    for _k, _v in _ms.items():
                        mask_stats[_k].append(_v)
                    if cfg.verbose:
                        _tot = max(1, _ms['n_total'])
                        print(f"[run] event {event_idx}: segments "
                              f"total={_ms['n_total']:,} "
                              f"visible={_ms['n_visible']:,} "
                              f"masked={_ms['n_masked']:,} "
                              f"({100.0 * _ms['n_masked'] / _tot:.1f}%)"
                              + (f" unmatched={_ms['n_unmatched']:,}"
                                 if _ms['n_unmatched'] else ""))

                # The input points themselves, by input row id, when those --
                # not the voxels -- are what is written.  Voxelization then
                # serves the proximity and merging steps only; see
                # particle.voxelize.store.
                _input_rows = (_rows_by_input_id(particles)
                               if _store_points else None)

                # skip merge_duplicates when voxelizer subsumes it
                if merge_processor is not None and not (voxelizer and voxelizer.merge_duplicates):
                    _t = time.perf_counter()
                    particles = merge_processor.process(particles)
                    _ev_t['merge_dup'] = time.perf_counter() - _t
                    profile['merge_duplicates'] += _ev_t['merge_dup']

                if voxelizer is not None:
                    _t = time.perf_counter()
                    particles = voxelizer.process(particles)
                    _ev_t['voxelize'] = time.perf_counter() - _t
                    profile['voxelize'] += _ev_t['voxelize']
                    # The voxmap is written further down, after preprocessing
                    # and id renumbering, so it describes the particle list
                    # that is actually stored.

                if preprocessor is not None:
                    _t = time.perf_counter()
                    particles = preprocessor.process(particles)
                    _ev_t['defragment'] = time.perf_counter() - _t
                    profile['defragment'] += _ev_t['defragment']

                # ── Orphan resolution: repair dangling parent_id / ancestor_id ──────
                # Must run before ParticlePartitioner so the genealogy tree is
                # consistent for all conditions and merge_em_showers.
                resolve_orphans(particles, verbose=cfg.verbose)

                # ── Renumber ids densely ───────────────────────────────────
                # The reader hands out id == arange(n), but defragmentation
                # then spawns particles with fresh ids and drops others, so by
                # here the ids have gaps and `id` is no longer a row index.
                # Renumber to 0..n-1 in list order and remap the genealogy.
                # Runs after resolve_orphans, so every parent_id / ancestor_id
                # already refers to a particle that is present.
                _idmap = {int(_p.id): _k for _k, _p in enumerate(particles)}
                for _k, _p in enumerate(particles):
                    _p.parent_id = _idmap.get(int(_p.parent_id), _k)
                    _p.ancestor_id   = _idmap.get(int(_p.ancestor_id),   _k)
                for _k, _p in enumerate(particles):
                    _p.id = _k

                # ── Interaction-ID completeness ─────────────────────────────
                # Runs after resolve_orphans so the parent chains reported in
                # the diagnostic are the repaired ones.
                if _check_int_id:
                    validate_interaction_ids(particles,
                                             raise_on_missing=True,
                                             verbose=cfg.verbose)
                elif not _warned_int_id:
                    _miss = validate_interaction_ids(particles,
                                                     raise_on_missing=False)
                    if _miss:
                        _warned_int_id = True

                if _check_ancestor_id:
                    validate_ancestor_ids(particles, raise_on_missing=True,
                                      verbose=cfg.verbose)
                elif not _warned_ancestor_id:
                    if validate_ancestor_ids(particles, raise_on_missing=False):
                        _warned_ancestor_id = True

                # ── Particle statistics (after preprocessing, before partition) ──
                _pc_lens = [len(p.point_cloud) for p in particles]
                _nonzero = [s for s in _pc_lens if s > 0]

                # ── Empty-image guard ───────────────────────────────────────
                # Every particle having an empty point cloud means the event
                # holds no charge at all.  This is nearly always a config
                # error (wrong seg/inst file, wrong step_key) rather than
                # physics, so halt unless explicitly allowed.
                #
                # The exception is an event the readout never saw: deposits
                # are there, but every one arrived outside the readout
                # window -- an interaction late enough that its charge
                # reaches the anode after the last tick.  That is the
                # detector, not the config, so it is written out empty (the
                # event numbering stays aligned with the input) and the
                # guard stays armed for everything else.
                if not _nonzero and _wholly_outside_window(_hs):
                    n_out_of_window_events += 1
                    _why = (f"none of its {_hs['n_deposits']:,} deposits "
                            f"arrived inside the readout window "
                            f"({_hs['n_before_window']:,} before, "
                            f"{_hs['n_after_window']:,} after)")
                    print(f"[run] event {event_idx}: {_why}; "
                          f"written as an empty event.")
                    _issues.record(Issue.OUTSIDE_READOUT_WINDOW, _why,
                                   event=event_idx)
                elif not _nonzero:
                    _msg = (
                        f"Event {event_idx}: empty image — all "
                        f"{len(particles)} particle(s) have an empty point "
                        f"cloud, so the event contains no points."
                    )
                    if not _allow_empty_image:
                        raise RuntimeError(
                            f"{_msg}  This usually indicates a configuration "
                            f"error rather than real physics: check "
                            f"io.input_path, reader.step_key/ass_key, and (in "
                            f"JAXTPC mode) that reader.jaxtpc_seg_path and "
                            f"reader.jaxtpc_inst_path point at the seg/step and "
                            f"hits/inst files respectively.  Set "
                            f"allow_empty_image=true to record it in the "
                            f"output's issues/ group and go on instead."
                        )
                    _issues.record(
                        Issue.EMPTY_IMAGE,
                        f"all {len(particles)} particle(s) have an empty "
                        f"point cloud", event=event_idx)
                    if not _warned_empty_image:
                        import warnings
                        warnings.warn(
                            f"{_msg}  allow_empty_image=true, so processing "
                            f"continues; every such event is recorded in "
                            f"issues/, and this warning is issued only once.",
                            UserWarning,
                            stacklevel=2,
                        )
                        _warned_empty_image = True

                stats['n_particles_in'].append(len(particles))
                stats['n_nonzero_pc'].append(len(_nonzero))
                stats['pc_size_min'].append(min(_nonzero) if _nonzero else 0)
                stats['pc_size_max'].append(max(_nonzero) if _nonzero else 0)
                stats['pc_size_mean'].append(
                    sum(_nonzero) / len(_nonzero) if _nonzero else 0.0
                )

                # The creation time AbsorbLEScatter breaks its last ties with.
                set_creation_times(particles, getattr(store, 'last_kinematics', None))

                # ParticlePartitioner creates and initialises the checker
                # internally; backend-specific kwargs are forwarded via **kwargs.
                _t = time.perf_counter()
                partitioner = ParticlePartitioner(
                    particles          = particles,
                    distance_threshold = cfg.distance_threshold,
                    backend            = cfg.checker.name,
                    n_jobs             = int(cfg.checker.get("n_jobs", -1)),
                    enable_diagnostics = cfg.enable_diagnostics,
                    verbose            = cfg.verbose,
                    chunk_size         = int(cfg.checker.get("chunk_size", 512)),
                    block_size         = int(cfg.checker.get("block_size", 128)),
                )
                _ev_t['init'] = time.perf_counter() - _t
                profile['partitioner_init'] += _ev_t['init']

                _t = time.perf_counter()
                partitions = partitioner.partition_combined(conditions, verbose=cfg.verbose)
                _ev_t['partition'] = time.perf_counter() - _t
                profile['partition_combined'] += _ev_t['partition']
                stats['n_partitions'].append(len(partitions))

                _t = time.perf_counter()
                partitioner.checker.cleanup()
                _ev_t['cleanup'] = time.perf_counter() - _t
                profile['checker_cleanup'] += _ev_t['cleanup']

                # ── Step-1 fragment representatives ────────────────────────
                # Deduplicate: rep_lookup maps every original particle ID to
                # its representative; collect unique reps via identity dict.
                fragments = list(
                    {id(r): r for r in partitioner.rep_lookup.values()}.values()
                )

                # A piece defragmentation cut off a track, standing alone, is
                # still part of that track: relabel its fragment before the
                # snapshot, so it is not LE, and join it to the track's
                # instance after step 2.
                _pieces = find_split_pieces(fragments, particles)
                relabel_split_pieces(_pieces)

                # A delta ray its track hides: its points join the track's
                # fragment; the particle stays kDelta with its own points.
                _buried = find_buried_deltas(fragments, particles, _delta_standoff,
                                             _delta_voxel)
                fragments = merge_buried_deltas(fragments, _buried, particles)
                stats['n_buried_deltas'].append(len(_buried))

                # Capture fragment membership NOW.  merge_em_showers returns
                # the surviving representatives themselves as the instances --
                # every instance object is also a fragment object -- and
                # overwrites their member_ids and sem_type in place.  Reading
                # fragment membership afterwards silently attributes most
                # particles to the wrong fragment.
                _frag_groups = snapshot_groups(fragments)
                # Delta rays the size rule made LE and proximity put in their
                # track: written like the buried ones, as kDelta rows.  Found
                # now, on the clouds step 1 grouped; relabelled before the
                # layout, after everything that reads LE off the particle.
                _absorbed = find_absorbed_deltas(_frag_groups, particles)

                # ── Step-2 EM shower instance merger ───────────────────────
                _t = time.perf_counter()
                instances = attach_split_pieces(merge_em_showers(fragments),
                                                _pieces)
                _ev_t['em_merge'] = time.perf_counter() - _t
                profile['merge_em_showers'] += _ev_t['em_merge']

                # Output filtering only — the algorithms above always ran on
                # the full set.
                _insts_out = ([i for i in instances if not _is_le(i)]
                              if _drop_le_scatter else instances)
                if _instance_output == 'traceable':
                    _insts_out = select_traceable_instances(
                        _insts_out, particles, verbose=cfg.verbose)
                _inst_groups = snapshot_groups(_insts_out)

                # Every non-LE particle must belong to some instance, whether
                # or not that instance is written.  Checked against the full
                # list so the result does not depend on instance_output.
                _covered: set = set()
                for _inst in instances:
                    _covered.update(int(m) for m in
                                    (_inst.member_ids
                                     if _inst.member_ids is not None
                                     else [_inst.id]))
                _uncovered = [int(_p.id) for _p in particles
                              if not _is_le(_p) and int(_p.id) not in _covered]
                if _uncovered:
                    raise RuntimeError(
                        f"Event {event_idx}: {len(_uncovered)} non-LE particle(s) "
                        f"have no instance after step-2 merging: "
                        f"{_uncovered[:10]}"
                        f"{'...' if len(_uncovered) > 10 else ''}"
                    )

                # ── Store the input points instead of the voxels ──────────
                # Plain EDepSim, store=points: every voxel knows the input rows
                # it was made from (the voxmap, tracked for provenance), so a
                # particle's voxels expand back into exactly its own deposits.
                if _input_rows is not None:
                    for _p in particles:
                        _vm = getattr(_p, 'voxmap', None)
                        if _vm is None or _vm[1] is None:
                            if len(_p.point_cloud):
                                raise RuntimeError(
                                    f"Event {event_idx}: particle {_p.id} has "
                                    f"{len(_p.point_cloud)} voxels but no voxel "
                                    f"map, so its input points cannot be "
                                    f"recovered.")
                            continue
                        _ids = np.asarray(_vm[1], dtype=np.int64)
                        _p.point_cloud = _input_rows[_ids].astype(np.float32, copy=False)

                # ── JAXTPC group ownership ─────────────────────────────────
                # Which hits belong to which reconstructed object.  Hits
                # attach to groups and groups attach to one particle, so this
                # one table answers it for instances and fragments alike --
                # see pysupera.provenance.  Absent outside JAXTPC mode, where
                # there are no hits to group.  Settled before the layout
                # because the truth cloud is laid out by it.
                _t = time.perf_counter()
                _d2g = getattr(store, 'last_deposit_to_group', None)
                _owner = None
                if _d2g is not None:
                    _owner = build_group_owners(
                        particles, _d2g, _n_groups_of(store),
                        check=_check_group_owner,
                        resolve=_owner_resolve, report=_owner_report)
                    _straddle_total += int(
                        _owner_report.get('n_straddled', 0) or 0)

                # ── Per-hit labels (JAXTPC) ────────────────────────────────
                # Settled while the particles still carry the clouds they were
                # partitioned on: for pixel those are the hits, and each hit's
                # particle is read off its voxel map.
                _labels = None
                _planes = getattr(store, 'last_planes', None)
                if _jaxtpc and _planes is not None:
                    _hit_idx = getattr(store, 'last_hit_index', None)
                    if _hit_points and _hit_idx is not None:
                        _rp = np.full(len(_hit_idx), -1, dtype=np.int64)
                        for _p in particles:
                            _vm = getattr(_p, 'voxmap', None)
                            if _vm is not None and _vm[1] is not None:
                                _rp[np.asarray(_vm[1], dtype=np.int64)] = int(_p.id)
                        _labels = build_hit_labels(
                            _planes, particles, _frag_groups, _inst_groups,
                            row_particle=_rp, hit_index=_hit_idx)
                        check_pixel_labels(_labels)
                    elif _owner is not None:
                        _labels = build_hit_labels(
                            _planes, particles, _frag_groups, _inst_groups,
                            owner=_owner)
                    if _labels is not None:
                        for _d in _labels:
                            _f = _d['fragment_id']
                            label_stats['n_hits'].append(len(_f))
                            label_stats['n_traced'].append(int((_f >= 0).sum()))

                # ── points/flat: the true deposits behind the hits (JAXTPC) ─
                # Each segment follows its group to the owning particle, so the
                # cloud nests in the same fragments and instances the hits do.
                if _jaxtpc:
                    _segs = getattr(store, 'last_truth_segments', None)
                    if _segs is None or _owner is None:
                        for _p in particles:
                            _p.truth_cloud = np.zeros((0, len(TRUTH_COLUMNS)),
                                                      dtype=np.float32)
                    else:
                        _ts = attach_truth_clouds(
                            particles, _owner, _segs[0], _segs[1],
                            voxel_size=_truth_voxel, origin=_truth_origin)
                        for _k, _v in _ts.items():
                            truth_stats[_k].append(_v)
                    for _p in particles:
                        _p.point_cloud = _p.truth_cloud

                # ── Write ───────────────────────────────────────────────────
                # Every fragment and instance a hit is labelled with gets a
                # row, whether or not it holds points of its own.
                _keep = set()
                for _d in (_labels or ()):
                    _keep.update(np.unique(_d['fragment_id']).tolist())
                    _keep.update(np.unique(_d['instance_id']).tolist())
                _keep.discard(-1)
                # A delta ray merged into its track keeps its own row, as
                # kDelta, however it got there.
                _keep.update(int(_f.id) for _f, _h, _n in _buried)
                relabel_absorbed_deltas(_absorbed)
                _keep.update(int(_p.id) for _p in _absorbed)
                stats['n_absorbed_deltas'].append(len(_absorbed))
                # first_* / last_* per instance, from the steps whose
                # deposits it collected, and the same per fragment for the
                # fragment rows that head no instance.
                _inst_kin = _frag_kin = None
                _st = getattr(store, 'last_steps', None)
                _tk = getattr(store, 'last_kinematics', None)
                if _st is not None and _tk is not None:
                    _spid = step_particles(
                        len(_st['steps']), particles,
                        group=_st.get('group'), group_owner=_owner)
                    _inst_kin = instance_kinematics(
                        _inst_groups, particles, _st['steps'], _st['owner'],
                        _spid, _tk, counted=_st.get('counted'))
                    _heads = {int(_g.rep_id) for _g in _inst_groups}
                    _frag_kin = instance_kinematics(
                        [_g for _g in _frag_groups if int(_g.rep_id) not in _heads],
                        particles, _st['steps'], _st['owner'],
                        _spid, _tk, counted=_st.get('counted'))
                _layout = build_layout(particles, _frag_groups, _inst_groups,
                                       vertices=getattr(store, 'last_vertices', None),
                                       keep=_keep,
                                       kinematics=_tk,
                                       inst_kinematics=_inst_kin,
                                       frag_kinematics=_frag_kin)
                writer.append_event(_layout, entry=_in_idx)
                # ── Voxel mapping ──────────────────────────────────────────
                # Built from the final particle list, so split particles carry
                # their own share of the mapping and dropped ones contribute
                # nothing.  Written after the layout, so each particle is named
                # by its row in the output (its id there), -1 when it has none.  Records are rebuilt here rather than reused from
                # voxelizer.last_diagnostics, which still describes the
                # pre-defragmentation list.
                if _write_voxmap:
                    _t = time.perf_counter()
                    from pysupera.preproc import VoxelizeRecord
                    _recs = []
                    _vrow = _layout.to_rows([int(_p.id) for _p in particles])
                    for _p, _r in zip(particles, _vrow.tolist()):
                        _vm = getattr(_p, 'voxmap', None)
                        if _vm is None:
                            continue
                        _off, _ids = _vm
                        _recs.append(VoxelizeRecord(
                            particle_id    = int(_r),
                            n_before       = int(len(_ids)),
                            n_after        = int(len(_off) - 1),
                            input_ids      = _ids,
                            voxel_offsets  = _off,
                        ))
                    vox_writer.append_event(_recs)
                    _ev_t['write_voxmap'] = time.perf_counter() - _t
                    profile['write_voxmap'] += _ev_t['write_voxmap']

                _sources.append(getattr(store, 'last_input', None) or 0,
                                getattr(store, 'last_input_event', _in_idx),
                                getattr(store, 'last_jaxtpc_entry', None))
                if hasattr(writer, 'set_event_ids'):
                    _id = _sources.identity(len(_sources) - 1)
                    if _id is not None:
                        writer.set_event_ids(_id)
                if _labels is not None:
                    # Partitioner ids -> the ids written: rows of this event.
                    for _d in _labels:
                        _d['fragment_id'] = _layout.to_rows(_d['fragment_id'])
                        _d['instance_id'] = _layout.to_rows(_d['instance_id'])
                    writer.append_hit_labels(_labels)

                if _owner is None:
                    writer.append_group_owners(np.zeros(0, dtype=np.int32))
                else:
                    # Record the fragment, not the particle: only a fraction
                    # of particles get a row, so a particle id would often
                    # name something the reader cannot resolve.  Every
                    # fragment with points does get one (one without would be
                    # written -1).  The instance is left out entirely -- it
                    # follows from the fragment.
                    _frag_of = {int(m): int(g.rep_id)
                                for g in _frag_groups for m in g.member_ids}
                    # LE per fragment, as in points/flat and hit_labels.
                    _le_of = fragment_le(particles, _frag_groups)
                    writer.append_group_owners(
                        _layout.to_rows(remap_owners(_owner, _frag_of)),
                        le_flags(_owner, _le_of),
                        getattr(store, 'last_group_volume_offsets', ()))
                _ev_t['write_ev'] = time.perf_counter() - _t
                profile['write_event'] += _ev_t['write_ev']

                # Update progress bar with per-event stats
                _bar.update(1)
                _bar.set_postfix(
                    p=len(particles),
                    parts=len(partitions),
                    prt_ms=f"{_ev_t.get('partition', 0)*1e3:.0f}",
                    wev_ms=f"{_ev_t.get('write_ev', 0)*1e3:.0f}",
                )

            _bar.close()
            writer.write_event_sources(_sources)
            writer.write_issues(_issues)

    # ── Post-run repack (opt-in) ───────────────────────────────────────────
    # Runs only after every writer above has been closed, so the file is
    # complete and every dataset's final length is known.
    _repack_cfg = cfg.get("repack", {}) or {}
    if bool(_repack_cfg.get("enabled", False)):
        from pysupera.io import repack, voxmap_path
        _rc_comp = _repack_cfg.get("compression", None)
        _rc_opts = _repack_cfg.get("compression_opts", None)
        _targets = [cfg.io.output_path]
        if _write_voxmap:
            _targets.append(voxmap_path(cfg.io.output_path))
        for _tgt in _targets:
            repack(str(_tgt),
                   compression=None if _rc_comp in (None, "") else str(_rc_comp),
                   compression_opts=None if _rc_opts is None else int(_rc_opts))

    # ── End-of-run summary report ──────────────────────────────────────────
    if n_events > 0 and cfg.get("report", True):
        _W   = 34                          # label column width
        _SEP = "-" * (_W + 35)

        def _agg(vals):
            """Return (min, mean, max) for a list of numbers."""
            return min(vals), sum(vals) / len(vals), max(vals)

        # ── Particle / partition statistics ───────────────────────────────
        print(f"\n[run] Run statistics  ({n_events} event(s))")
        print(f"  {'Metric':<{_W}} {'min':>10} {'mean':>10} {'max':>10}")
        print(f"  {_SEP}")

        _int_rows = [
            ("Particles in",            stats['n_particles_in']),
            ("Particles w/ non-zero PC", stats['n_nonzero_pc']),
            ("PC size  min",             stats['pc_size_min']),
            ("PC size  max",             stats['pc_size_max']),
        ]
        for label, vals in _int_rows:
            lo, mu, hi = _agg(vals)
            print(f"  {label:<{_W}} {int(lo):>10,} {mu:>10.1f} {int(hi):>10,}")

        lo, mu, hi = _agg(stats['pc_size_mean'])
        print(f"  {'PC size  mean':<{_W}} {lo:>10.2f} {mu:>10.2f} {hi:>10.2f}")

        print(f"  {_SEP}")
        lo, mu, hi = _agg(stats['n_partitions'])
        print(f"  {'Partitions (final)':<{_W}} {int(lo):>10,} {mu:>10.1f} {int(hi):>10,}")
        if _delta_standoff > 0:
            lo, mu, hi = _agg(stats['n_buried_deltas'])
            print(f"  {'Delta rays into track':<{_W}} {int(lo):>10,} {mu:>10.1f} {int(hi):>10,}")
        lo, mu, hi = _agg(stats['n_absorbed_deltas'])
        print(f"  {'LE delta rays in track':<{_W}} {int(lo):>10,} {mu:>10.1f} {int(hi):>10,}")

        # ── JAXTPC readout visibility (only when the reader reported it) ───
        if mask_stats.get('n_total'):
            print(f"\n[run] JAXTPC segment visibility  ({n_events} event(s))")
            print(f"  {'Metric':<{_W}} {'min':>10} {'mean':>10} {'max':>10}")
            print(f"  {_SEP}")
            for label, key in (
                ("Segments in seg file",     'n_total'),
                ("Visible (above threshold)", 'n_visible'),
                ("Masked out (undetected)",  'n_masked'),
                ("Attached to a particle",   'n_attached'),
            ):
                lo, mu, hi = _agg(mask_stats[key])
                print(f"  {label:<{_W}} {int(lo):>10,} {mu:>10.1f} {int(hi):>10,}")

            _tot = sum(mask_stats['n_total'])
            _msk = sum(mask_stats['n_masked'])
            _unm = sum(mask_stats['n_unmatched'])
            print(f"  {_SEP}")
            print(f"  {'Masked fraction (all events)':<{_W}} "
                  f"{100.0 * _msk / max(1, _tot):>9.2f}%")
            if _unm:
                # Visible in the readout but carrying a track ID absent from
                # the EDepSim particle list, so they reach no point cloud.
                print(f"  {'Visible but unmatched':<{_W}} "
                      f"{_unm:>10,} ({100.0 * _unm / max(1, _tot):.2f}%)")

        # ── Pixel geometry, and what the data made of it ──────────────────
        # Printed in full because it is configuration, and configuration that
        # silently disagrees with the data is the failure this check exists
        # to prevent.  'stated' means applied as given and verified against
        # the truth deposits; 'fitted' means measured from them, which makes
        # the same comparison circular.
        # Re-read: a volume is checked on the first event that has enough
        # of its groups, which need not be the first event.
        _pixel_geom_report = (getattr(store, 'pixel_geometry_report', None)
                              or _pixel_geom_report)
        if _pixel_geom_report:
            print(f"\n[run] Pixel geometry  ({len(_pixel_geom_report)} volume(s))")
            for _v, _g in enumerate(_pixel_geom_report):
                if _g is None:
                    import warnings
                    from pysupera.readers.pixel_hits import MIN_GROUPS
                    _why = (f"pixel geometry of volume {_v} was applied but "
                            f"never checked: no event gave it {MIN_GROUPS} "
                            f"groups with both hits and truth deposits")
                    print(f"  volume {_v}  [stated, UNCHECKED]  {_why}")
                    warnings.warn(_why, UserWarning, stacklevel=2)
                    continue
                _m = _g.get('measured') or {}
                _src = _g.get('source', 'stated')
                print(f"  volume {_v}  [{_src}]  "
                      f"pitch {_g['pitch_mm']:.4f} mm   "
                      f"v {_g['drift_velocity_mm_us']:.4f} mm/us   "
                      f"dt {_g['time_step_us']:.4f} us   "
                      f"drift {_g['drift_direction']:+d}   "
                      f"anode {_g['x_anode_mm']:+.1f} mm   "
                      f"ref tick {_g.get('reference_tick', 0):g}")
                if _m:
                    print(f"             data says  "
                          f"pitch {_m['pitch_mm']:.4f} mm   "
                          f"{describe_measured_drift(_m)}   "
                          f"drift {_m['drift_direction']:+d}")
                _r = _g.get('residual_mm') or {}
                if _r:
                    print(f"             residual   "
                          f"x {_r['x']:.2f}   y {_r['y']:.2f}   z {_r['z']:.2f} mm"
                          f"   over {_g.get('n_groups', 0):,} groups"
                          + (f" of {_g['checked_on']}"
                             if _g.get('checked_on') else ""))
                _off = _g.get('reference_tick_offset_mm')
                if _off:
                    print(f"             reference tick sits {_off:+.1f} mm "
                          f"from the data (not an error: it is a choice)")

        # ── Detected hits (hit mode only) ─────────────────────────────────
        if hit_stats.get('n_hits'):
            print(f"\n[run] JAXTPC detected hits  ({n_events} event(s))")
            print(f"  {'Metric':<{_W}} {'min':>10} {'mean':>10} {'max':>10}")
            print(f"  {_SEP}")
            for label, key in (
                ("Pixel hits in the file", 'n_decoded'),
                ("Pixels in the sensor image", 'n_sensor_pixels'),
                ("Pixel hits kept",        'n_hits'),
                ("Attached to a particle", 'n_attached'),
                ("Groups in the event",    'n_groups'),
                ("Deposits in the seg file", 'n_deposits'),
            ):
                if not hit_stats.get(key):
                    continue
                lo, mu, hi = _agg(hit_stats[key])
                print(f"  {label:<{_W}} {int(lo):>10,} {mu:>10.1f} {int(hi):>10,}")
            _unm = sum(hit_stats.get('n_unmatched', [0]))
            _hit = sum(hit_stats['n_hits'])
            print(f"  {_SEP}")

            # A deposit whose drift time plus interaction time lands past the
            # last tick is never recorded at all.  The loss scales with t0,
            # so it biases a comparison against deposit mode rather than just
            # shrinking it -- which is why it is reported and not inferred.
            _cut = sum(hit_stats.get('n_below_threshold', [0]))
            _dec = sum(hit_stats.get('n_decoded', [0]))
            # Hits whose pixel the sensor image does not hold: shares of a
            # pixel whose summed response stayed under JAXTPC's threshold.
            _off = sum(hit_stats.get('n_off_sensor', [0]))
            if _off:
                print(f"  {'Off the sensor image':<{_W}} "
                      f"{_off:>10,} ({100.0 * _off / max(1, _dec):.1f}%)")
            # Sensor pixels no kept hit lands on.  Zero when the hits file
            # decomposes its sensor file; anything else is a pixel the model
            # sees and the labels do not describe.
            _unl = sum(hit_stats.get('n_sensor_unlabelled', [0]))
            if _unl:
                _sen = sum(hit_stats.get('n_sensor_pixels', [0]))
                print(f"  {'Sensor pixels left unlabelled':<{_W}} "
                      f"{_unl:>10,} ({100.0 * _unl / max(1, _sen):.2f}%)")
            if _cut:
                print(f"  {'Below the charge threshold':<{_W}} "
                      f"{_cut:>10,} ({100.0 * _cut / max(1, _dec):.1f}%)")
            _dep = sum(hit_stats.get('n_deposits', [0]))
            _aft = sum(hit_stats.get('n_after_window', [0]))
            _bef = sum(hit_stats.get('n_before_window', [0]))
            if _dep and (_aft or _bef):
                print(f"  {'Deposits past the readout window':<{_W}} "
                      f"{_aft:>10,} ({100.0 * _aft / _dep:.1f}%)")
                if _bef:
                    print(f"  {'Deposits before it opened':<{_W}} "
                          f"{_bef:>10,} ({100.0 * _bef / _dep:.1f}%)")
            if n_out_of_window_events:
                print(f"  {'Events wholly outside it':<{_W}} "
                      f"{n_out_of_window_events:>10,} "
                      f"({100.0 * n_out_of_window_events / max(1, n_events):.1f}%)"
                      f"  -- written empty")

            # A reconstructed x beyond its own volume's faces.  Counted, never
            # clipped: with a nominal t0 the drift coordinate is an inference,
            # and clipping it would invent a wall the reconstruction lacks.
            _out = sum(hit_stats.get('n_outside_volume', [0]))
            if _out:
                print(f"  {'Points outside their volume':<{_W}} "
                      f"{_out:>10,} ({100.0 * _out / max(1, _hit):.2f}%)"
                      f"  -- kept, not clipped")
            if _unm:
                # A hit whose group names a track the EDepSim file does not
                # list; it reaches no point cloud.
                print(f"  {'Unmatched to any particle':<{_W}} "
                      f"{_unm:>10,} ({100.0 * _unm / max(1, _hit):.2f}%)")
            if _straddle_total:
                # A group whose hits ended up in two fragments.  Impossible
                # for truth deposits; normal here, because the readout gaps
                # are what defragmentation cuts at.  Resolved by majority.
                _gt = sum(hit_stats.get('n_groups', [0])) or 1
                print(f"  {'Groups split across fragments':<{_W}} "
                      f"{_straddle_total:>10,} ({100.0 * _straddle_total / _gt:.2f}%)"
                      f"  -- resolved by majority")

        # ── Truth cloud (pixel hit mode) ──────────────────────────────────
        if truth_stats.get('n_segments'):
            _seg = sum(truth_stats['n_segments'])
            _own = sum(truth_stats['n_owned'])
            _row = sum(truth_stats['n_rows'])
            print(f"\n[run] True deposits behind the hits  ({n_events} event(s))")
            print(f"  {'Segments in the seg file':<{_W}} {_seg:>10,}")
            print(f"  {'Behind an owned group':<{_W}} {_own:>10,}"
                  f" ({100.0 * _own / max(1, _seg):.1f}%)")
            _how = ('segments' if _truth_voxel is None
                    else f'{_truth_voxel} mm voxels')
            print(f"  {'points/flat rows (' + _how + ')':<{_W}} {_row:>10,}")
        if label_stats.get('n_hits'):
            _nh = sum(label_stats['n_hits']); _nt = sum(label_stats['n_traced'])
            print(f"  {'Hits labelled (hit_labels)':<{_W}} {_nt:>10,}"
                  f" of {_nh:,} ({100.0 * _nt / max(1, _nh):.1f}%)")

        # ── Time profile ──────────────────────────────────────────────────
        total = sum(profile.values())
        print(f"\n[run] Time profile  ({n_events} event(s))")
        print(f"  {'Stage':<{_W}} {'Total (s)':>10} {'Per event (ms)':>15} {'%':>7}")
        print(f"  {_SEP}")
        for stage, secs in sorted(profile.items(), key=lambda x: -x[1]):
            pct = 100.0 * secs / total if total > 0 else 0.0
            print(f"  {stage:<{_W}} {secs:>10.3f} {1000*secs/n_events:>15.2f} {pct:>6.1f}%")
        print(f"  {_SEP}")
        print(f"  {'TOTAL':<{_W}} {total:>10.3f} {1000*total/n_events:>15.2f} {'100.0':>6}%")

    # Last, so it is what a log's tail shows.
    print("\n" + _issues.report())
    print("[run] Done.")


if __name__ == "__main__":
    main()
