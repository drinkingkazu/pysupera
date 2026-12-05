"""
Writer and reader for the 4.x on-disk format (4.3.0 written).

One particle table, and each point stored exactly once.  See
:mod:`pysupera.layout` for how a single event's ordering, row selection and
group ranges are decided; this module only puts the result on disk and reads
it back.  (The module keeps its ``_v3`` name; 3.x files are not readable --
regenerate them.)

Layout
------
::

    format_version   scalar str  "4.3.0"
    n_events         scalar int64
    events/offsets   (n_events+1,) int64   particle rows per event
    events/input, events/input_event, events/jaxtpc_entry, inputs/*
                                           4.1: which input each event came
                                           from (one output may hold several)
    events/event_id, events/job_id, events/job_event
                                           4.1, dprod productions: the event's
                                           identity, copied from the input;
                                           see pysupera.identity
    points/offsets   (n_events+1,) int64   point rows per event
    points/flat      (N, C) float32        one row per voxel (or deposit)
    points/columns   (C,) str              the column names; JAXTPC input:
                                           x, y, z [mm], t [us], dE [MeV],
                                           dX [cm], theta, phi [rad], p [MeV/c]
    hit_labels/volume{V}/plane{P}/         JAXTPC input: one entry per hit of
                                           that plane, in the hits file's CSR
                                           order (attrs: source, volume, plane)
        fragment_id   (H,) int32           -1 where the hit is not traced
        instance_id   (H,) int32           -1 where the hit is not traced
        is_le         (H,) bool            the hit's fragment is kLEScatter
        on_sensor     (H,) bool            pixel only: the hit's pixel is in
                                           the sensor image
        offsets       (n_events+1,) int64  hits per event
    particles/<col>  (M,)                  see _INT32 / _INT8 / _INT64 / _FLOAT64
    particles/<kin>  (M, 4) float64        see _VEC4: [x, y, z, t] (mm, ns)
                                           or [px, py, pz, E] (MeV, E total)
    particles/first_pos_nominal, last_pos_nominal
                     (M, 3) float32        4.3: first_pos / last_pos in the
                                           readout's nominal drift frame (mm);
                                           NaN unless *_status is 0
    particles/first_volume, last_volume, first_status, last_status
                     (M,) int8             4.3: volume of the true position
                                           (-1 none) and pysupera.nominal
                                           status (0 ok, 1 outside every
                                           volume, 2 no position, 3 no
                                           readout geometry)
    inter/offsets    (n_events+1,) int64   interaction rows per event
    inter/<col>      (K,)                  see _INTER
    inter/vertex_nominal (K, 3) float32,   4.3: the vertex x, y, z, time in
    inter/vertex_volume, vertex_status     the nominal drift frame, as for
                     (K,) int8             first_pos_nominal

Index conventions
-----------------
``id`` is the particle's **row within its event** (4.2): row
``events/offsets[ev] + id`` of the particle table, ``0 ... n-1`` in each event,
so ``v["pdg"][v["parent_id"]]`` is the parent's pdg.  ``parent_id``,
``ancestor_id``, ``frag_id``, ``inst_id``, ``frag_parent_id``,
``inst_parent_id`` and ``frag_inst_id`` are ids too, and so are
``groups/fragment_id`` and the ``fragment_id`` / ``instance_id`` of
``hit_labels``: each names a row of the same event, or is ``-1``.  Only some
of the partitioner's particles get a row, and they are numbered once the rows
are chosen; join back to the input on ``geant4_trackid``, never on ``id``.
Before 4.2 an id was the particle's index in the partitioner's full list, not
a row: read a 4.1 file through a ``{id: row}`` map.

Point ranges (``pc_*``, ``frag_pc_*``, ``inst_pc_*``) are stored **absolute**
into ``points/flat``, so a whole-file reader can slice them with no arithmetic.
:class:`EventView` rebases them to its own ``points`` array on read, so that
within a view *everything* is event-local and consistent -- ``v["pc_start"]``
indexes ``v.points`` directly.  Mixing the two bases is the easiest mistake
this format allows, so the view does not expose the mixture.

With JAXTPC input (3.3.0) points/flat holds the true energy deposits behind
the hits, voxelized: a segment belongs to whichever particle owns its JAXTPC
group.  The hits themselves stay in the JAXTPC hits file; hit_labels says, per
hit, which fragment and instance it belongs to (``frag_inst_id`` on a fragment
row names its instance).

``frag_id == id`` marks a fragment representative and ``inst_id == id`` an
instance representative; ``-1`` means the particle heads no group there.

LE is decided per fragment (see :mod:`pysupera.layout`): a fragment is wholly
LE -- ``frag_sem_type == kLEScatter`` -- or not, so ``[frag_pc_start,
frag_pc_end)`` is all of it.  An instance holds its non-LE fragments in
``[inst_pc_start, inst_pc_le_start)`` and its LE fragments in
``[inst_pc_le_start, inst_pc_end)``.  The per-hit and per-group ``is_le``
flags follow the same rule.  A particle's own ``sem_type`` is unchanged, so a
``kLEScatter`` particle absorbed into a track has ``sem_type == kLEScatter``
and non-LE points.

Kinematics: ``mass``, ``start_*`` (creation) and ``end_*`` (destruction) are
the row's own Geant4 particle's; a split piece of a track carries its track's.
``first_*`` / ``last_*`` are on instance rows only: the start of the first and
the end of the last step the instance collected (counted steps only -- the
file attribute ``kinematics_steps`` says which: ``visible``, seen by the
readout, or ``all`` -- of Geant4 particles with a non-LE member in it).  A
shower has no ``last_*``.  NaN where unknown; see pysupera.kinematics.

``interaction_id`` is a row index into this event's slice of the interactions
table, so the vertex a particle came from is one lookup away.  Interactions no
stored particle references are dropped and the rest renumbered, which is why
the original vertex row survives as ``vertex_id``.

Nominal frame (4.3): ``*_nominal`` is where the readout puts a point,
assuming the interaction at Geant4 ``t = 0``: ``x - drift_direction *
drift_velocity * t``, ``y`` and ``z`` unchanged (:mod:`pysupera.nominal`), the
frame of the JAXTPC hits.  The physical ``first_pos`` / ``last_pos`` and
vertex ``x, y, z`` are unchanged.  A 4.2 file has none of these columns, and
the reader leaves them out.
"""

from __future__ import annotations

import os
import numpy as np

from .io import _compress_kwargs, _chunk_rows, _CHUNK_TARGET_BYTES_META
from .utils import SemanticType as _ST

_LE_CODE = _ST.kLEScatter.value

#: 4.2.0: a particle id is its row within the event (4.1 and earlier: its
#: index in the partitioner's full list, so not a row).
#: 4.3.0: nominal-frame endpoints and vertices (pysupera.nominal).
FORMAT_VERSION_V3 = "4.3.0"

#: points/flat's columns when nothing else is given: a deposit, as the plain
#: EDepSim reader produces it.  JAXTPC input adds direction and momentum.
DEFAULT_POINT_COLUMNS = ('x', 'y', 'z', 'time', 'dE', 'dX')

#: The ``points_energy`` root attribute when points/flat has a ``dE`` column:
#: true deposited energy in MeV.  Every pysupera run writes one -- with
#: JAXTPC input the stored points are the deposits behind the hits -- so a
#: reader need not take the energy column's meaning from ``hit_energy``,
#: which describes the cloud the partitioning ran on.
POINTS_ENERGY_TRUE_DE = "true_dE_MeV"

#: Rows per chunk when points/flat is chunked by column: 64 KiB of float32.
_COLUMN_CHUNK_ROWS = 16384

#: Entries per chunk of a hit_labels array.
_LABEL_CHUNK_ROWS = 65536

_INT32 = ("id", "geant4_trackid", "parent_id", "ancestor_id",
          "pdg", "parent_pdg",
          # The true Geant4 parent.  parent_id points at the nearest *stored*
          # ancestor, which is usually not the real one -- only ~17% of
          # particles are written -- so the real link is kept separately.
          "geant4_parent_trackid", "geant4_parent_pdg",
          "interaction_id", "interaction_type",
          "frag_id", "frag_merge_count", "frag_parent_id",
          "inst_id", "inst_merge_count", "inst_parent_id",
          # The instance a fragment row belongs to (3.3.0); -1 on other rows.
          "frag_inst_id")
_INT8 = ("sem_type", "frag_sem_type", "inst_sem_type")
# A fragment is one run.  An instance is two adjacent runs, non-LE then LE,
# so three fenceposts describe it: start <= le_start <= end.
_INT64 = ("pc_start", "pc_end",
          "frag_pc_start", "frag_pc_end",
          "inst_pc_start", "inst_pc_le_start", "inst_pc_end")
_FLOAT64 = ("mass",)
#: (M, 4) float64 kinematics; see pysupera.layout.KINEMATICS_COLUMNS.
_VEC4 = ("start_pos", "start_mom", "first_pos", "first_mom",
         "last_pos", "last_mom", "end_pos", "end_mom")
#: 4.3: (M, 3) float32, first_pos / last_pos in the nominal drift frame,
#: and the volume and status of each (pysupera.nominal).
_NOM3 = ("first_pos_nominal", "last_pos_nominal")
_NOM_INT8 = ("first_volume", "last_volume", "first_status", "last_status")
COLUMNS = _INT32 + _INT8 + _INT64 + _FLOAT64 + _VEC4 + _NOM3 + _NOM_INT8

_DTYPE = {**{c: np.int32 for c in _INT32},
          **{c: np.int8 for c in _INT8 + _NOM_INT8},
          **{c: np.int64 for c in _INT64},
          **{c: np.float64 for c in _FLOAT64 + _VEC4},
          **{c: np.float32 for c in _NOM3}}

#: Width of a 2-D column, 1 for the rest.
def _width(c):
    return 4 if c in _VEC4 else 3 if c in _NOM3 or c in _INTER_NOM3 else 1

# Ranges are stored absolute, so every one of these needs the event's point
# base added as events are appended.
_POINT_RANGE_COLS = ("pc_start", "pc_end",
                     "frag_pc_start", "frag_pc_end",
                     "inst_pc_start", "inst_pc_le_start", "inst_pc_end")

# Interactions table.  part_* index this event's particle rows, pc_* the point
# array; both are rebased by the reader exactly as the particle columns are.
# interaction_id is this table's own dense index -- the value particles carry
# in their own interaction_id column.  vertex_id is the link back to the
# EDepSim vertex row, and survives the renumbering that drops dead vertices.
_INTER_I32 = ("interaction_id", "vertex_id", "part_start", "part_end")
_INTER_I64 = ("pc_start", "pc_end")
_INTER_F32 = ("x", "y", "z", "time", "energy_sum", "ke_sum")
_INTER_STR = ("reaction",)
#: 4.3: the vertex in the nominal drift frame, its volume and status.
_INTER_NOM3 = ("vertex_nominal",)
_INTER_I8 = ("vertex_volume", "vertex_status")
INTER_COLUMNS = (_INTER_I32 + _INTER_I64 + _INTER_F32 + _INTER_STR
                 + _INTER_NOM3 + _INTER_I8)
_INTER_DTYPE = {**{c: np.int32 for c in _INTER_I32},
                **{c: np.int64 for c in _INTER_I64},
                **{c: np.float32 for c in _INTER_F32 + _INTER_NOM3},
                **{c: np.int8 for c in _INTER_I8},
                **{c: object for c in _INTER_STR}}

_INTER_POINT_COLS = ("pc_start", "pc_end")
_INTER_PART_COLS = ("part_start", "part_end")


class EventWriterV3:
    """Incremental writer.  One :meth:`append_event` call per event."""

    def __init__(self, path, compression="lz4", compression_opts=None,
                 points=None, columns=None):
        import h5py
        self._path = path
        self._ckw = _compress_kwargs(compression, compression_opts)
        self._f = h5py.File(path, "w")
        self._n_events = 0
        self._n_rows = 0
        self._n_points = 0
        self._n_inter = 0
        #: points/flat's columns, named in the file as points/columns.
        self._pt_columns = tuple(columns or DEFAULT_POINT_COLUMNS)
        self._pt_ndim = len(self._pt_columns)
        #: hit_labels planes, fixed by the first event that writes them.
        self._labels = None
        #: How points/flat is stored: ``chunks`` ('columns' or 'rows'),
        #: ``bitshuffle`` (bool), ``energy_mantissa_bits`` (int or None).
        p = dict(points or {})
        self._pt_chunks = str(p.get("chunks", "rows"))
        if self._pt_chunks not in ("rows", "columns"):
            raise ValueError(f"points chunks must be 'rows' or 'columns', "
                             f"got {self._pt_chunks!r}")
        self._pt_bitshuffle = bool(p.get("bitshuffle", False))
        eb = p.get("energy_mantissa_bits", None)
        self._pt_energy_bits = None if eb is None else int(eb)
        self._create()

    def _create(self):
        import h5py
        f = self._f
        f.create_dataset("format_version", data=FORMAT_VERSION_V3)
        f.create_dataset("n_events", data=np.int64(0))
        if "dE" in self._pt_columns:
            f.attrs["points_energy"] = POINTS_ENERGY_TRUE_DE
        rows = _chunk_rows(1, target_bytes=_CHUNK_TARGET_BYTES_META)
        for grp in ("events", "points"):
            g = f.create_group(grp)
            g.create_dataset("offsets", data=np.zeros(1, dtype=np.int64),
                             maxshape=(None,), chunks=(rows,))
        if self._pt_chunks == "columns":
            pt_chunks = (_COLUMN_CHUNK_ROWS, 1)
        else:
            pt_chunks = (_chunk_rows(self._pt_ndim), self._pt_ndim)
        if self._pt_bitshuffle:
            import hdf5plugin
            pt_filter = dict(hdf5plugin.Bitshuffle(cname="lz4"))
        else:
            pt_filter = self._ckw
        self._pt_filter = pt_filter
        f["points"].create_dataset(
            "flat", shape=(0, self._pt_ndim), maxshape=(None, self._pt_ndim),
            dtype=np.float32, chunks=pt_chunks, **pt_filter)
        f["points"].create_dataset("columns", data=np.array(
            self._pt_columns, dtype=h5py.string_dtype()))
        g = f.create_group("inter")
        g.create_dataset("offsets", data=np.zeros(1, dtype=np.int64),
                         maxshape=(None,), chunks=(rows,))
        for c in INTER_COLUMNS:
            dt = (h5py.string_dtype() if c in _INTER_STR
                  else _INTER_DTYPE[c])
            w = () if _width(c) == 1 else (_width(c),)
            g.create_dataset(c, shape=(0,) + w, maxshape=(None,) + w, dtype=dt,
                             chunks=(rows,) + w, **self._ckw)

        # groups/: JAXTPC group -> owning particle id, one int32 per group,
        # -1 where no stored particle claims it.  Written only in JAXTPC
        # mode; absent otherwise.  volume_offsets records where each volume's
        # groups start so (volume, local group) is recoverable.
        gg = f.create_group("groups")
        gg.create_dataset("offsets", data=np.zeros(1, dtype=np.int64),
                          maxshape=(None,), chunks=(rows,))
        # Only the fragment is stored.  The instance is recoverable from it
        # positionally -- a fragment's points lie inside exactly one
        # instance's block -- so storing it too would be duplication.  See
        # pysupera.provenance.instance_of_groups.
        gg.create_dataset("fragment_id", shape=(0,), maxshape=(None,),
                          dtype=np.int32, chunks=(_chunk_rows(1, 4),),
                          **self._ckw)
        # is_le is exact at group level: a group's deposits belong to one
        # particle, and so to one fragment, whose LE-ness the flag carries.
        gg.create_dataset("is_le", shape=(0,), maxshape=(None,),
                          dtype=np.int8, chunks=(_chunk_rows(1, 1),),
                          **self._ckw)
        gg.create_dataset("volume_offsets", shape=(0,), maxshape=(None,),
                          dtype=np.int64, chunks=(rows,))
        gg.create_dataset("volume_offsets_index",
                          data=np.zeros(1, dtype=np.int64),
                          maxshape=(None,), chunks=(rows,))
        self._n_groups = 0
        self._n_voloff = 0

        pg = f.create_group("particles")
        for c in COLUMNS:
            dt = _DTYPE[c]
            w = _width(c)
            rows_c = _chunk_rows(w, np.dtype(dt).itemsize,
                                 _CHUNK_TARGET_BYTES_META)
            pg.create_dataset(c, shape=(0,) + ((w,) if w > 1 else ()),
                              maxshape=(None,) + ((w,) if w > 1 else ()),
                              dtype=dt,
                              chunks=(rows_c,) + ((w,) if w > 1 else ()),
                              **self._ckw)

    def append_group_owners(self, frag_owner, is_le=None, volume_offsets=()):
        """
        Append one event's group-ownership table.

        Must be called once per event, in the same order as
        :meth:`append_event`.  Pass empty arrays for events with no group
        information, so the per-event offsets stay aligned.
        """
        g = self._f["groups"]
        frag_owner = np.asarray(frag_owner, dtype=np.int32)
        n = len(frag_owner)
        if is_le is None:
            is_le = np.zeros(n, dtype=np.int8)
        is_le = np.asarray(is_le, dtype=np.int8)
        if len(is_le) != n:
            raise ValueError(
                f"is_le must match the owner array: {len(is_le)} vs {n}")
        for name, arr in (("fragment_id", frag_owner), ("is_le", is_le)):
            ds = g[name]
            ds.resize(self._n_groups + n, axis=0)
            if n:
                ds[self._n_groups:self._n_groups + n] = arr
        self._n_groups += n
        off = g["offsets"]
        off.resize(off.shape[0] + 1, axis=0)
        off[-1] = self._n_groups

        vo = np.asarray(volume_offsets, dtype=np.int64)
        vds = g["volume_offsets"]
        vds.resize(self._n_voloff + len(vo), axis=0)
        if len(vo):
            vds[self._n_voloff:self._n_voloff + len(vo)] = vo
        self._n_voloff += len(vo)
        vidx = g["volume_offsets_index"]
        vidx.resize(vidx.shape[0] + 1, axis=0)
        vidx[-1] = self._n_voloff

    def append_hit_labels(self, labels):
        """
        Append one event's per-hit labels (see :mod:`pysupera.hit_labels`).

        *labels* is one dict per (volume, plane).  The planes are fixed by the
        first event; a later event must not bring a new one (a plane it lacks
        gets zero entries, so every plane's offsets stay aligned).
        """
        f = self._f
        by_key = {(d["volume"], d["plane"]): d for d in labels}
        if self._labels is None:
            self._labels = {}
            root = f.require_group("hit_labels")
            for (v, p), d in sorted(by_key.items()):
                g = root.create_group(f"volume{v}/plane{p}")
                g.attrs["source"] = d["source"]
                g.attrs["volume"] = int(v)
                g.attrs["plane"] = int(p)
                g.create_dataset("offsets", data=np.zeros(1, dtype=np.int64),
                                 maxshape=(None,))
                cols = [("fragment_id", np.int32), ("instance_id", np.int32),
                        ("is_le", bool)]
                if "on_sensor" in d:
                    cols.append(("on_sensor", bool))
                for name, dt in cols:
                    g.create_dataset(name, shape=(0,), maxshape=(None,),
                                     dtype=dt, chunks=(_LABEL_CHUNK_ROWS,),
                                     **self._pt_filter)
                self._labels[(v, p)] = (g, [c for c, _ in cols])
        extra = set(by_key) - set(self._labels)
        if extra:
            raise ValueError(f"hit_labels: planes {sorted(extra)} first "
                             f"appear after the first event")
        for key, (g, cols) in self._labels.items():
            d = by_key.get(key)
            n = 0 if d is None else len(d["fragment_id"])
            base = int(g["offsets"][-1])
            for c in cols:
                ds = g[c]
                ds.resize(base + n, axis=0)
                if n:
                    ds[base:base + n] = d[c]
            off = g["offsets"]
            off.resize(off.shape[0] + 1, axis=0)
            off[-1] = base + n

    def set_meta(self, meta: dict) -> None:
        """
        Record how this file was produced, as root attributes.

        Only a handful of short strings, but they remove a guess.  Most
        (``point_source``, ``hit_energy``, ``hit_x_from``) describe the cloud
        the *partitioning* ran on, not points/flat, whose energy column the
        writer states itself in ``points_energy``.
        """
        for k, v in meta.items():
            if v is not None:
                self._f.attrs[str(k)] = str(v)

    def append_event(self, layout):
        """Append one event described by an :class:`~pysupera.layout.EventLayout`."""
        cols = layout.columns
        n_rows = len(layout.rows)
        n_pts = layout.n_points

        # ---- points -------------------------------------------------------
        pts = self._f["points/flat"]
        pts.resize(self._n_points + n_pts, axis=0)
        if n_pts:
            block = np.zeros((n_pts, self._pt_ndim), dtype=np.float32)
            cursor = 0
            for p in layout.order:
                pc = np.asarray(p.point_cloud, dtype=np.float32)
                k = len(pc)
                if k:
                    take = min(pc.shape[1], self._pt_ndim)
                    block[cursor:cursor + k, :take] = pc[:, :take]
                cursor += k
            if self._pt_energy_bits is not None:
                block[:, 4] = round_mantissa(block[:, 4], self._pt_energy_bits)
            pts[self._n_points:self._n_points + n_pts] = block

        # ---- particle columns ---------------------------------------------
        base = self._n_points
        for c in COLUMNS:
            ds = self._f[f"particles/{c}"]
            ds.resize(self._n_rows + n_rows, axis=0)
            if n_rows:
                vals = np.asarray(cols[c], dtype=_DTYPE[c])
                if c in _POINT_RANGE_COLS:
                    # Shift into absolute file coordinates, leaving the -1
                    # sentinel (particle heads no group at this level) alone.
                    vals = np.where(vals >= 0, vals + base, -1).astype(_DTYPE[c])
                ds[self._n_rows:self._n_rows + n_rows] = vals

        # ---- interactions ---------------------------------------------------
        inter = layout.interactions or {}
        n_int = len(inter.get("vertex_id", ()))
        for c in INTER_COLUMNS:
            ds = self._f[f"inter/{c}"]
            ds.resize(self._n_inter + n_int, axis=0)
            if n_int:
                if c in _INTER_STR:
                    ds[self._n_inter:self._n_inter + n_int] = [
                        (x.decode() if isinstance(x, bytes) else str(x))
                        for x in inter[c]]
                    continue
                vals = np.asarray(inter[c], dtype=_INTER_DTYPE[c])
                if c in _INTER_POINT_COLS:
                    vals = np.where(vals >= 0, vals + base, -1).astype(_INTER_DTYPE[c])
                elif c in _INTER_PART_COLS:
                    vals = np.where(vals >= 0, vals + self._n_rows, -1
                                    ).astype(_INTER_DTYPE[c])
                ds[self._n_inter:self._n_inter + n_int] = vals
        self._n_inter += n_int

        # ---- fenceposts ----------------------------------------------------
        self._n_rows += n_rows
        self._n_points += n_pts
        self._n_events += 1
        for grp, total in (("events", self._n_rows), ("points", self._n_points),
                           ("inter", self._n_inter)):
            ds = self._f[f"{grp}/offsets"]
            ds.resize(self._n_events + 1, axis=0)
            ds[self._n_events] = total
        self._f["n_events"][()] = np.int64(self._n_events)

    def write_event_sources(self, sources):
        """Store each event's input and identity (:class:`~pysupera.identity.EventSources`)."""
        sources.write(self._f, self._n_events)

    def write_issues(self, log):
        """Store the run's :class:`~pysupera.issues.IssueLog` as issues/."""
        from .issues import write_issues
        write_issues(self._f, log)

    def close(self):
        if self._f is not None:
            self._f.close()
            self._f = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


#: label-layout names of particle columns whose content is not what the other
#: layout's name says (they hold the mctruth row, not the Geant4 track id)
_LABEL_NAMES = {"geant4_trackid": "track_id", "geant4_parent_trackid": "parent_track_id"}


class LabelWriter(EventWriterV3):
    """Labels only, one group per event (``io.layout=label``)::

        entry_NNNNNN/particles/<column>      as in the other layout, without pc_*;
                                             geant4_trackid and geant4_parent_trackid
                                             are track_id and parent_track_id: the
                                             mctruth particle row (step file track_id)
        entry_NNNNNN/interactions/<column>   likewise; part_* index particles
        entry_NNNNNN/volume_V/fragment_id    row g-1 is group g of volume V (-1 none)
        entry_NNNNNN/volume_V/is_le          likewise
        entry_NNNNNN attrs                   event_id, job_id, job_event (dprod input)
        events/, inputs/, issues/            as in the other layout

    No points and no per-hit labels: a hit's fragment is that of its group.
    """

    def __init__(self, path, **_):
        import h5py
        import hdf5plugin
        self._path = path
        self._zkw = dict(hdf5plugin.Blosc(cname="zstd", clevel=4,
                                          shuffle=hdf5plugin.Blosc.SHUFFLE))
        self._f = h5py.File(path, "w")
        self._f.create_dataset("format_version", data=FORMAT_VERSION_V3)
        self._f.create_dataset("n_events", data=np.int64(0))
        self._f.attrs["layout"] = "label"
        self._f.create_group("events")
        self._n_events = 0
        self._entry = None

    def _put(self, g, name, x):
        x = np.asarray(x)
        # one chunk: an event is read whole
        g.create_dataset(name, data=x, **(dict(chunks=x.shape, **self._zkw)
                                          if x.size else {}))

    def set_event_ids(self, ids):
        """Identity of the event just appended ({event_id, job_id, job_event})."""
        for k, v in ids.items():
            if v is not None:
                self._entry.attrs[k] = int(v)

    def append_event(self, layout):
        import h5py
        self._entry = e = self._f.create_group(f"entry_{self._n_events:06d}")
        g = e.create_group("particles")
        for c in COLUMNS:
            if "pc_" not in c:
                # kinematics come from float32 tables and steps
                dt = np.float32 if _DTYPE[c] is np.float64 else _DTYPE[c]
                self._put(g, _LABEL_NAMES.get(c, c), np.asarray(layout.columns[c], dtype=dt))
        g = e.create_group("interactions")
        inter = layout.interactions or {}
        for c in INTER_COLUMNS:
            if c in _INTER_POINT_COLS:
                continue
            x = inter.get(c, ())
            if c in _INTER_STR:
                # variable length: an all-empty column is not a 1-byte type
                g.create_dataset(c, data=[v.decode() if isinstance(v, bytes) else str(v)
                                          for v in x], dtype=h5py.string_dtype())
            else:
                x = np.asarray(x, dtype=_INTER_DTYPE[c])
                if _width(c) > 1:
                    x = x.reshape(-1, _width(c))
                self._put(g, c, x)
        self._n_events += 1
        self._f["n_events"][()] = np.int64(self._n_events)

    def append_hit_labels(self, labels):
        pass

    def append_group_owners(self, frag_owner, is_le=None, volume_offsets=()):
        frag_owner = np.asarray(frag_owner, dtype=np.int32)
        le = (np.zeros(len(frag_owner), bool) if is_le is None
              else np.asarray(is_le).astype(bool))
        edges = [int(o) for o in volume_offsets] + [len(frag_owner)]
        for v in range(len(edges) - 1):
            # a volume's first slot is the unused group 0
            a, b = edges[v] + 1, edges[v + 1]
            g = self._entry.create_group(f"volume_{v}")
            self._put(g, "fragment_id", frag_owner[a:b])
            self._put(g, "is_le", le[a:b])


class EventView:
    """One event's rows and points, as plain arrays."""

    __slots__ = ("columns", "points", "event", "interactions")

    def __init__(self, columns, points, event, interactions=None):
        self.columns = columns
        self.points = points
        self.event = event
        #: per-interaction arrays; ``columns["interaction_id"]`` indexes these
        self.interactions = interactions or {}

    def __len__(self):
        return len(self.columns["id"])

    def __getitem__(self, name):
        return self.columns[name]

    @property
    def is_fragment(self):
        """Boolean mask: this row represents a fragment."""
        return self.columns["frag_id"] == self.columns["id"]

    @property
    def is_instance(self):
        """Boolean mask: this row represents an instance."""
        return self.columns["inst_id"] == self.columns["id"]

    def interaction_of(self, row):
        """The interactions-table row this particle belongs to, or ``None``."""
        k = int(self.columns["interaction_id"][row])
        if k < 0 or not self.interactions:
            return None
        return {c: self.interactions[c][k] for c in self.interactions}

    def points_of(self, row, level=None, le=None):
        """
        Points of *row*.

        *level* selects whose points: ``None`` for the particle's own,
        ``'frag'`` or ``'inst'`` for its group's.  *le* selects which kind:
        ``None`` for all, ``False`` for non-LE only, ``True`` for LE only.
        At fragment level the answer is all or nothing, a fragment being
        wholly LE or not; at particle level *le* is ignored.

        Every combination is one contiguous slice.
        """
        arr = self.points
        c = self.columns
        if level == "inst":
            s, ls, e = (int(c["inst_pc_start"][row]),
                        int(c["inst_pc_le_start"][row]),
                        int(c["inst_pc_end"][row]))
            if s < 0:
                return arr[:0]
            lo, hi = {None: (s, e), False: (s, ls), True: (ls, e)}[le]
            return arr[lo:hi]
        if level == "frag":
            s, e = int(c["frag_pc_start"][row]), int(c["frag_pc_end"][row])
            is_le = int(c["frag_sem_type"][row]) == _LE_CODE
            if s < 0 or (le is not None and bool(le) != is_le):
                return arr[:0]
            return arr[s:e]
        s, e = int(c["pc_start"][row]), int(c["pc_end"][row])
        return arr[:0] if s < 0 else arr[s:e]

    def group_of_points(self, level="frag"):
        """
        One group id per point: the representative ``id`` of the fragment
        (``level='frag'``) or instance (``'inst'``) whose range holds it,
        -1 for a point no stored group claims.

        Read from the group ranges on representative rows only -- never
        from ``pc_start``/``pc_end``, which say which *particle* deposited a
        point, a different question.  Every point is in at most one range per
        level, so the answer is unique; see :func:`check_ranges`.
        """
        n = len(self.points)
        c = self.columns
        if level not in ("frag", "inst"):
            raise ValueError(f"level must be 'frag' or 'inst', got {level!r}")
        rows = np.flatnonzero(self.is_fragment if level == "frag"
                              else self.is_instance)
        out = np.full(n, -1, dtype=np.int32)
        for r in rows:
            s, e = int(c[f"{level}_pc_start"][r]), int(c[f"{level}_pc_end"][r])
            if s >= 0 and e > s:
                out[s:e] = c["id"][r]
        return out

    def is_le_point(self):
        """
        Per point, whether it is LE: whether the fragment holding it is a
        ``kLEScatter`` fragment.  Covers the points of unwritten instances
        too, which no instance's LE run does.
        """
        c = self.columns
        out = np.zeros(len(self.points), dtype=bool)
        for r in np.flatnonzero(self.is_fragment):
            s, e = int(c["frag_pc_start"][r]), int(c["frag_pc_end"][r])
            if s >= 0 and int(c["frag_sem_type"][r]) == _LE_CODE:
                out[s:e] = True
        return out

    def __repr__(self):
        return (f"EventView(event={self.event}, rows={len(self)}, "
                f"points={len(self.points)})")


class EventStoreV3:
    """Reader for a 4.x file."""

    def __init__(self, path):
        import h5py
        self._f = h5py.File(path, "r")
        ver = self._f["format_version"][()]
        ver = ver.decode() if isinstance(ver, bytes) else str(ver)
        if not ver.startswith("4."):
            self._f.close()
            hint = ("Regenerate it with this version of run_pysupera: 4.0.0 "
                    "moved LE to the fragment and changed what inst_pc_end "
                    "means, so 3.x files are not read." if ver.startswith("3.")
                    else "Use pysupera.io.EventStore for 2.x files.")
            raise ValueError(f"{path!r} is format {ver}, not 4.x.  {hint}")
        self.format_version = ver
        #: Which steps an instance's first_* / last_* may come from.
        self.kinematics_steps = str(self._f.attrs.get("kinematics_steps", ""))
        self._ev = self._f["events/offsets"][:]
        self._po = self._f["points/offsets"][:]
        self._io = (self._f["inter/offsets"][:]
                    if "inter/offsets" in self._f else None)
        c = self._f["points"].get("columns")
        #: points/flat's column names (older files: the six deposit columns)
        self.point_columns = (tuple(x.decode() if isinstance(x, bytes) else str(x)
                                    for x in c[()]) if c is not None
                              else DEFAULT_POINT_COLUMNS)

    def __len__(self):
        return int(self._f["n_events"][()])

    def event_ids(self):
        """``{event_id, job_id, job_event}`` arrays (4.1, dprod inputs), or None."""
        from .identity import ID_COLUMNS
        ev = self._f["events"]
        if not all(c in ev for c in ID_COLUMNS):
            return None
        return {c: ev[c][:] for c in ID_COLUMNS}

    def event_sources(self):
        """
        Where each event came from (4.1): ``{'input', 'input_event',
        'jaxtpc_entry'}`` arrays and ``'inputs'``, ``{role: [path, ...]}``;
        None for a 4.0 file.
        """
        ev = self._f["events"]
        if "input" not in ev:
            return None
        out = {c: ev[c][:] for c in ("input", "input_event", "jaxtpc_entry")}
        g = self._f["inputs"]
        out["inputs"] = {r: [x.decode() if isinstance(x, bytes) else str(x)
                             for x in g[r][()]] for r in g}
        return out

    def __getitem__(self, ev):
        n = len(self)
        if ev < -n or ev >= n:
            raise IndexError(f"event {ev} out of range for {n} events")
        if ev < 0:
            ev += n
        a, b = int(self._ev[ev]), int(self._ev[ev + 1])
        pa, pb = int(self._po[ev]), int(self._po[ev + 1])
        pg = self._f["particles"]
        # a 4.2 file has no nominal-frame columns: left out, not invented
        cols = {c: pg[c][a:b] for c in COLUMNS if c in pg}
        # Rebase the absolute point ranges onto this event's slice, leaving
        # the -1 sentinel alone, so every index in the view shares one origin.
        for c in _POINT_RANGE_COLS:
            v = cols[c]
            cols[c] = np.where(v >= 0, v - pa, -1).astype(v.dtype)
        inter: dict = {}
        if self._io is not None:
            ia, ib = int(self._io[ev]), int(self._io[ev + 1])
            ig = self._f["inter"]
            for c in INTER_COLUMNS:
                if c not in ig:
                    continue
                v = ig[c][ia:ib]
                if c in _INTER_STR:
                    inter[c] = np.array(
                        [x.decode() if isinstance(x, bytes) else str(x)
                         for x in v], dtype=object)
                    continue
                if c in _INTER_POINT_COLS:
                    v = np.where(v >= 0, v - pa, -1).astype(v.dtype)
                elif c in _INTER_PART_COLS:
                    v = np.where(v >= 0, v - a, -1).astype(v.dtype)
                inter[c] = v
        return EventView(cols, self._f["points/flat"][pa:pb], ev, inter)

    def true_x_shift(self, ev):
        """
        Per point, what to add to ``x`` to recover the true drift position.

        ``true_x = view.points[:, 0] + store.true_x_shift(ev)``.  Zero
        everywhere except a pixel hit-mode run read with a nominal t0, and
        absent from files written before the column existed.
        """
        ds = self._f["points"].get("true_x_shift")
        if ds is None:
            return None
        po = self._f["points/offsets"]
        a, b = int(po[ev]), int(po[ev + 1])
        return ds[a:b]

    def hit_labels(self, ev):
        """
        Event *ev*'s per-hit labels: ``{(volume, plane): {name: array}}``,
        each array aligned with that plane's hits in the JAXTPC hits file,
        plus ``'source'`` (the plane's name there).  Empty for files without
        them.  Plain HDF5 too: ``hit_labels/volume{V}/plane{P}/``.
        """
        root = self._f.get("hit_labels")
        out = {}
        if root is None:
            return out
        for vname in root:
            for pname in root[vname]:
                g = root[vname][pname]
                off = g["offsets"]
                a, b = int(off[ev]), int(off[ev + 1])
                d = {k: g[k][a:b] for k in g if k != "offsets"}
                d["source"] = g.attrs.get("source", pname)
                out[(int(g.attrs["volume"]), int(g.attrs["plane"]))] = d
        return out

    def issues(self):
        """
        The run's recorded issues (:func:`pysupera.issues.read_issues`), or
        None for a file written before they were.
        """
        from .issues import read_issues
        return read_issues(self._f)

    def group_owners(self, ev):
        """
        ``(fragment_id, is_le, volume_offsets)`` for event *ev*, or
        ``(None, None, None)`` when the file carries no group table
        (non-JAXTPC runs).

        *fragment_id* and *is_le* are indexed by event-global group number.
        ``fragment_id`` is the owning fragment's id (its row in the event),
        -1 where no fragment claims the group: one that left no hit on the
        sensor image.  ``is_le`` is 1 where that fragment is kLEScatter.
        The owning *instance* is not stored -- derive it with
        :func:`pysupera.provenance.instance_of_groups`.  *volume_offsets*
        says where each volume's groups begin: volume ``V``'s local group
        ``g`` is ``volume_offsets[V] + g``.  A hit's local group is
        ``np.repeat(group_ids, group_sizes)`` on its plane in the hits file,
        since those arrays are per group record, not per hit.  See
        :mod:`pysupera.provenance`.
        """
        if "groups/fragment_id" not in self._f:
            return None, None, None
        go = self._f["groups/offsets"]
        if ev + 1 >= go.shape[0]:
            return None, None, None
        a, b = int(go[ev]), int(go[ev + 1])
        vi = self._f["groups/volume_offsets_index"]
        va, vb = int(vi[ev]), int(vi[ev + 1])
        le = (self._f["groups/is_le"][a:b] if "groups/is_le" in self._f
              else np.zeros(b - a, dtype=np.int8))
        return (self._f["groups/fragment_id"][a:b], le,
                self._f["groups/volume_offsets"][va:vb])

    def close(self):
        if self._f is not None:
            self._f.close()
            self._f = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def open_writer_v3(path, compression="lz4", compression_opts=None,
                   points=None, columns=None):
    """
    Open an :class:`EventWriterV3`: *points* sets how points/flat is stored
    and *columns* names its columns.
    """
    return EventWriterV3(path, compression, compression_opts, points, columns)


def round_mantissa(a, bits):
    """
    Round float32 values to *bits* mantissa bits, to nearest.

    The relative error is at most ``2**-(bits + 1)`` at every magnitude, and
    the zeroed low bits compress to almost nothing under bitshuffle.  Zero,
    infinities and NaN are left as they are.
    """
    a = np.ascontiguousarray(a, dtype=np.float32)
    drop = 23 - int(bits)
    if drop <= 0:
        return a
    u = a.view(np.uint32).astype(np.uint64)
    half = np.uint64(1) << np.uint64(drop - 1)
    keep = ~((np.uint64(1) << np.uint64(drop)) - np.uint64(1))
    r = (((u + half) & keep) & np.uint64(0xFFFFFFFF)).astype(np.uint32).view(np.float32)
    special = ~np.isfinite(a)
    if special.any():
        r = np.where(special, a, r)
    return r


def read_events_v3(path):
    """Open an :class:`EventStoreV3`."""
    return EventStoreV3(path)


def check_ranges(path, max_report=20):
    """
    Look for group ranges that claim rows they do not own, in a written file.

    Member rows are not stored, so a range cannot be compared with its
    members' counts after the fact; what the file does show is the symptom.
    Fragment slices and instance slices must each tile without overlapping,
    since a row belongs to one fragment and one instance.  Files written before the layout checked this at write time
    (an empty fragment of an unwritten instance could claim the rows of the
    particles its members sorted around) show up here.

    Returns a list of ``(event, cloud, level, a, b)`` for the first
    *max_report* overlapping pairs, where ``a`` and ``b`` are the two rows'
    ``(id, start, end)``; empty when the file is clean.
    """
    problems = []
    with read_events_v3(path) as st:
        for ev in range(len(st)):
            v = st[ev]
            c = v.columns
            clouds = [("points", "pc")]
            for cloud, tag in clouds:
                levels = {
                    "frag": (v.is_fragment,
                             [(f"frag_{tag}_start", f"frag_{tag}_end")]),
                    "inst": (v.is_instance,
                             [(f"inst_{tag}_start", f"inst_{tag}_end")]),
                }
                for level, (mask, pairs) in levels.items():
                    spans = []
                    for r in np.flatnonzero(mask):
                        for a, b in pairs:
                            s, e = int(c[a][r]), int(c[b][r])
                            if s >= 0 and e > s:
                                spans.append((s, e, int(c["id"][r])))
                    spans.sort()
                    for (s0, e0, i0), (s1, e1, i1) in zip(spans, spans[1:]):
                        if s1 < e0:
                            problems.append((ev, cloud, level,
                                             (i0, s0, e0), (i1, s1, e1)))
                            if len(problems) >= max_report:
                                return problems
    return problems
