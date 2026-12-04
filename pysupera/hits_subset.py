"""
Extract a viewer-sized slice of a JAXTPC hits file.

The viewers draw one row per hit, so by default every CSR entry is decoded
(:func:`decode_hits`) and written with each plane's per-group centres; the raw
CSR arrays (``charges_i16``, ``delta_*``) are left behind.  ``--centres-only``
keeps just the centres, a small fraction of the size.  Only the pre-format-3
names are read: from a format 3 hits file (``group_center_*``, ``offset_*``,
``charge``) only ``group_ids`` is copied.

Which centres those are depends on the readout JAXTPC simulated:

==========  =============  ==============================================
readout     plane group    centre arrays
==========  =============  ==============================================
``wire``    ``U/V/Y``      ``center_wires``, ``center_times``
``pixel``   ``Pixel``      ``center_py``, ``center_pz``, ``center_times``
==========  =============  ==============================================

Planes are found structurally -- any subgroup holding ``group_ids`` is one --
rather than by name, so a readout this module has never heard of still comes
through with whatever centres it stores.  ``config``'s attributes are copied
across as well, because ``readout_type`` is what tells the viewer which kind
of picture it is about to draw.

The output is gzip, because the browser reads HDF5 through h5wasm, which
supports gzip only.

    pysupera-hits-subset sim_wire_hits_0000.h5 hits_small.h5 --events 3
"""

from __future__ import annotations

import argparse
import os

#: Read by the viewer for every readout.
_COMMON = ("group_ids", "center_times", "peak_charges")

#: Readout-specific hit centres.  A plane keeps whichever of these it has;
#: listing both costs nothing and removes the need to identify the geometry
#: before deciding what to copy.
_CENTERS = ("center_wires", "center_py", "center_pz")

#: What the viewer reads.  Anything else is left behind.
KEEP = _COMMON + _CENTERS


def _plane_names(vol_group) -> list[str]:
    """Subgroups of one volume that are readout planes, in file order."""
    import h5py
    return [k for k in vol_group.keys()
            if isinstance(vol_group[k], h5py.Group)
            and "group_ids" in vol_group[k]]


#: Per-entry charge datasets JAXTPC writes, and the scale each is stored at.
_CHARGE = {"charges_i16": 32767.0, "charges_u16": 65535.0}


def decode_hits(plane) -> dict:
    """
    Every hit of one plane, in CSR order -- the order hit_labels is written in.

    Wire planes give ``hit_wire``; pixel planes ``hit_py`` and ``hit_pz``;
    both give ``hit_tick`` and ``hit_charge`` (the plane's own units: ENC for
    wire, ADC for pixel).  A plane whose arrays are longer than its
    ``group_sizes`` sum -- JAXTPC's old uint8 bug -- is refused, since every
    later group would decode at another group's cells.
    """
    import numpy as np
    sizes = plane["group_sizes"][:].astype(np.int64)
    n = int(sizes.sum())
    if len(plane["delta_times"]) != n:
        raise ValueError(
            f"{plane.name}: group_sizes sums to {n:,} but the CSR holds "
            f"{len(plane['delta_times']):,} entries -- a hits file written "
            f"with a uint8 group_sizes; regenerate it.")
    key = next((k for k in _CHARGE if k in plane), None)
    rep = lambda name: np.repeat(plane[name][:].astype(np.int32), sizes)
    out = {"hit_tick": (rep("center_times")
                        + plane["delta_times"][:n].astype(np.int32)).astype(np.int16)}
    if "center_wires" in plane:
        out["hit_wire"] = (rep("center_wires")
                           + plane["delta_wires"][:n].astype(np.int32)).astype(np.int16)
    else:
        out["hit_py"] = (rep("center_py")
                         + plane["delta_py"][:n].astype(np.int32)).astype(np.int16)
        out["hit_pz"] = (rep("center_pz")
                         + plane["delta_pz"][:n].astype(np.int32)).astype(np.int16)
    if key is not None:
        peak = np.repeat(plane["peak_charges"][:].astype(np.float32), sizes)
        out["hit_charge"] = (np.abs(peak) * plane[key][:n].astype(np.float32)
                             / np.float32(_CHARGE[key])).astype(np.float32)
    return out


def extract(src: str, dst: str, n_events: int = 3, level: int = 4,
            verbose: bool = True, hits: bool = True) -> dict:
    """
    Copy *n_events* worth of the plane arrays from *src* into *dst*.

    With *hits* (the default) every hit is decoded and written too
    (:func:`decode_hits`), which is what the viewers draw; without, only the
    group centres, a small fraction of the size.
    """
    import h5py
    try:
        import hdf5plugin       # noqa: F401  (registers Blosc/LZ4 for reading)
    except ImportError:
        pass

    n_ds = 0
    planes: set[str] = set()
    with h5py.File(src, "r") as fin, h5py.File(dst, "w") as fout:
        # Carry the run metadata over verbatim.  Only readout_type is read by
        # the viewer, but the group is a few attributes and a subset that
        # cannot say where it came from is a subset nobody trusts.
        if "config" in fin:
            cfg = fout.create_group("config")
            cfg.attrs.update(fin["config"].attrs)

        # event_NNN (JAXTPC format 1) or entry_NNNNNN (format 2); a file
        # holds one kind, so sorting keeps the entry order.
        events = sorted(k for k in fin.keys()
                        if k.startswith("event_") or k.startswith("entry_"))
        if n_events > 0:
            events = events[:n_events]
        for ek in events:
            # the entry's identity (source_event_idx, event_id, job_id, ...)
            fout.require_group(ek).attrs.update(fin[ek].attrs)
            for vol in sorted((k for k in fin[ek].keys() if k.startswith("volume_")),
                              key=lambda k: int(k.split("_")[1])):
                vg = fin[f"{ek}/{vol}"]
                for plane in _plane_names(vg):
                    planes.add(plane)
                    # A plane that carries only its centres (a subset of a
                    # subset, a hand-made file) has no hits to decode.
                    if hits and all(k in vg[plane] for k in
                                    ("group_sizes", "delta_times", "center_times")):
                        for name, arr in decode_hits(vg[plane]).items():
                            fout.create_dataset(
                                f"{ek}/{vol}/{plane}/{name}", data=arr,
                                compression="gzip", compression_opts=level)
                            n_ds += 1
                    for name in KEEP:
                        if name not in vg[plane]:
                            continue
                        fout.create_dataset(
                            f"{ek}/{vol}/{plane}/{name}",
                            data=vg[plane][name][:],
                            compression="gzip", compression_opts=level,
                        )
                        n_ds += 1
    out = {"events": len(events), "datasets": n_ds,
           "planes": sorted(planes),
           "readout": _readout_of(src),
           "size_before": os.path.getsize(src),
           "size_after": os.path.getsize(dst)}
    if verbose:
        print(f"[hits-subset] {src} -> {dst}: {len(events)} event(s), "
              f"{out['readout']} readout, plane(s) "
              f"{', '.join(out['planes']) or '(none)'}, "
              f"{n_ds} dataset(s), "
              f"{out['size_before'] / 1048576:.1f} MiB -> "
              f"{out['size_after'] / 1048576:.2f} MiB")
    return out


def _readout_of(path: str) -> str:
    """``'wire'`` or ``'pixel'`` for a hits file, without opening it twice."""
    import h5py
    from .readers.format_jaxtpc import read_readout_type
    with h5py.File(path, "r") as f:
        return read_readout_type(f)


def main() -> None:
    """Entry point for ``pysupera-hits-subset``."""
    p = argparse.ArgumentParser(
        prog="pysupera-hits-subset",
        description="Extract a gzip, viewer-sized slice of a JAXTPC hits file.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("src", help="JAXTPC hits (inst) HDF5 file, wire or pixel")
    p.add_argument("dst", help="Output file, gzip")
    p.add_argument("-n", "--events", type=int, default=3,
                   help="Number of events to copy; -1 for all")
    p.add_argument("-l", "--level", type=int, default=4, help="gzip level (1-9)")
    p.add_argument("--centres-only", action="store_true",
                   help="Skip the decoded hits and copy only the group centres")
    a = p.parse_args()
    if not 1 <= a.level <= 9:
        p.error("--level must be between 1 and 9")
    extract(a.src, a.dst, a.events, a.level, hits=not a.centres_only)
