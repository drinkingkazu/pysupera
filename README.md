# pysupera

<p align="center">
  <img src="figures/supera.png" alt="pysupera logo" width="320"/>
</p>

[![Tests](https://github.com/drinkingkazu/pysupera/actions/workflows/tests.yml/badge.svg)](https://github.com/drinkingkazu/pysupera/actions/workflows/tests.yml)

A Python library for grouping simulated LArTPC particles into physics partitions.
`pysupera` takes a list of reconstructed particles—each carrying a 3-D point cloud of detector hits—and merges spatially touching particles that satisfy configurable physical criteria into partition groups.

---

## Table of Contents

1. [Introduction](#introduction)
2. [Dependencies](#dependencies)
3. [Installation](#installation)
4. [Quick Start](#quick-start)
   - [Python API](#python-api)
   - [Interactive Event Viewer (`pysupera-app`)](#interactive-event-viewer-pysupera-app)
   - [Browser viewers](#browser-viewers)
5. [Workflow](#workflow)
   - [Input: the `Particle` object](#input-the-particle-object)
   - [Choosing a reader](#choosing-a-reader)
   - [Step 0 — Configuration](#step-0--configuration)
   - [Step 1 — Preprocessing](#step-1--preprocessing)
   - [Step 2 — Applying Conditions](#step-2--applying-conditions)
   - [Step 3 — Generating Partitions](#step-3--generating-partitions)
   - [Step 4 — Output](#step-4--output)
6. [Output File Format](#output-file-format)
   - [Point ordering, and why it matters](#point-ordering-and-why-it-matters)
   - [Reading points](#reading-points)
   - [Which particles are stored](#which-particles-are-stored)
   - [Particle columns](#particle-columns)
   - [Interaction columns](#interaction-columns)
   - [Identifying primaries](#identifying-primaries)
   - [ID conventions](#id-conventions)
   - [Wire and pixel readout](#wire-and-pixel-readout)
   - [Wire deposits and pixel hits](#wire-deposits-and-pixel-hits)
   - [What the output stores (JAXTPC input)](#what-the-output-stores-jaxtpc-input)
   - [Hit provenance (JAXTPC mode)](#hit-provenance-jaxtpc-mode)
     - [Seeing it](#seeing-it)
   - [Issues](#issues)
   - [Expert and debugging output](#expert-and-debugging-output)
7. [Training Data (PyTorch)](#training-data-pytorch)
   - [Voxel merging](#voxel-merging)
   - [Low-energy scatters](#low-energy-scatters--include_le)
   - [Distributed training](#distributed-training)
   - [Profiling and W&B logging](#profiling-and-wb-logging)
8. [CLI Usage](#cli-usage)
9. [Compute Backends](#compute-backends)
   - [Pipeline performance](#pipeline-performance)
10. [Algorithms](#algorithms)
   - [Voxelization](#voxelization-1)
   - [Defragmentation](#defragmentation-1)
   - [Partition-level Incremental Algorithm](#partition-level-incremental-algorithm)
   - [Proximity Check](#proximity-check)
   - [Condition Pipeline](#condition-pipeline)
11. [Conditions Reference](#conditions-reference)
12. [Diagnostics](#diagnostics)
13. [Assumptions](#assumptions)

---

## Introduction

In liquid-argon time-projection-chamber (LArTPC) simulations, each simulated particle (track, shower fragment, low-energy scatter, etc.) is associated with a set of 3-D space points.  Reconstruction algorithms typically produce one particle per connected sub-graph of the ionisation pattern, but physics processes—electromagnetic showers, low-energy scatters, secondary vertices—systematically fragment what is logically a single object into many reconstructed pieces.

`pysupera` reassembles those fragments into *partitions* by:

1. **Preprocessing** fragmented point clouds (optional).
2. **Selecting candidate pairs** using physical metadata (PDG code, semantic type, parent–child ancestry).
3. **Testing spatial proximity** between the merged point clouds of candidate partitions.
4. **Merging** touching candidates subject to condition-specific post-filters.

The result is a list of partitions, where each partition is a list of `Particle` objects that belong together physically.

---

## Dependencies

| Package | Required | Purpose |
|---|---|---|
| `numpy` | ✅ | Array operations throughout |
| `scipy` | ✅ | KDTree proximity checks (CPU backends), connected-components defragmentation |
| `h5py` | ✅ | HDF5 I/O (`EventStore`, `EventWriter`) |
| `hdf5plugin` | ✅ | Registers the Blosc/LZ4 HDF5 filters — needed to read JAXTPC inputs and to write `io.compression=lz4` |
| `hydra-core ≥ 1.3` | ✅ | Hierarchical configuration (CLI and programmatic) |
| `omegaconf ≥ 2.3` | ✅ | Config composition (dependency of Hydra) |
| `joblib` | optional | Parallel KDTree queries (`cpu-multi` backend) |
| `cupy` | optional | GPU pairwise distances (`bulk-gpu`, `gpu` defragmentation) |
| `cuml` (RAPIDS) | optional | GPU nearest-neighbour index (`gpu` backend) |
| `cudf`, `cugraph` (RAPIDS) | optional | Fully GPU defragmentation (`rapids` preprocessor) |
| `numba` | optional | CUDA kernel proximity checker (`numba` backend) |
| `torch` | optional | Training-data pipeline (`pysupera.torchdata`) |
| `psutil` | optional | Process and worker memory in `pysupera.profiling` (falls back to `/proc`) |
| `wandb` | optional | Weights & Biases logging of the training-data pipeline |

---

## Installation

```bash
# Clone or navigate to the pysupera repo root
cd /path/to/pysupera

# Editable install (recommended for development)
pip install -e .

# With GPU extras
pip install -e ".[gpu]"

# With Numba extras
pip install -e ".[numba]"

# With app (Dash interactive event viewer)
pip install -e ".[app]"

# With the PyTorch training-data pipeline
pip install -e ".[torch]"

# ... and Weights & Biases logging for it
pip install -e ".[torch,wandb]"

# With all dev tools
pip install -e ".[dev]"
```

---

## Quick Start

### Python API

```python
from pysupera import read_events
from pysupera.partitioner import ParticlePartitioner
from pysupera.conditions import PhotonDecay, TouchingEMShower, CombineLEScatters, AbsorbLEScatter

# Load particles for one event
with read_events("my_file.h5") as store:
    particles = list(store.iter_events())[0]

# Build the partitioner
partitioner = ParticlePartitioner(
    particles          = particles,
    distance_threshold = 5.0,   # mm (same units as point cloud coordinates)
    backend            = "cpu-single",
)

# Apply all conditions in one convergence loop
partitions = partitioner.partition_combined([
    PhotonDecay(),
    TouchingEMShower(),
    CombineLEScatters(),
    AbsorbLEScatter(),
])

print(f"{len(partitions)} partitions from {len(particles)} particles")
```

---

### Interactive Event Viewer (`pysupera-app`)

Install the app dependencies:

```bash
pip install -e ".[app]"
```

Launch the viewer:

```bash
pysupera-app                        # default: http://localhost:8050
pysupera-app --port 8080            # custom port
pysupera-app --host 0.0.0.0         # expose on the network
pysupera-app --debug                # enable Dash hot-reload
```

Then open the URL in a browser.  The sidebar lets you:

| Section | Controls |
|---|---|
| **INPUT** | HDF5 file path and event index |
| **INPUT FORMAT** | File format selector (`native` HDF5 or `edepsim_h5`); EDepSim-specific step/particle dataset keys and electron threshold |
| **PREPROCESSING** | Enable merge-duplicates and/or defragmentation; backend; semantic-type filter |
| **PARTITIONER** | Distance threshold, checker backend, `n_jobs` |
| **CONDITIONS** | Toggle each of the four conditions independently |
| **VIEW OPTIONS** | Show/hide legends; synchronise the two 3-D camera views; toggle **colour by sem type** (fast merged-trace rendering vs. per-particle instance colouring) |
| **PARTICLE FILTER** | Instantly show/hide particles by semantic type (no re-run needed); **Min points to display** hides small point clouds from the view without re-running the pipeline |

Hit **▶ Run** to execute the full pipeline and render two side-by-side 3-D point-cloud plots—original particles on the left, partitions on the right.

**Draw modes** (toggled via *colour by sem type* in VIEW OPTIONS):

| Mode | Left plot | Right plot | Speed |
|---|---|---|---|
| **by instance** (default) | One trace per particle, unique colour per ID; hover shows particle ID, PDG, parent | One trace per partition, unique colour per partition index | Slower for large events (many traces) |
| **by sem type** | One merged trace per semantic type with fixed colours | One merged trace per semantic type across all partitions | Fast — O(n\_sem\_types) traces regardless of event size |

The **PARTICLE FILTER** and **show legend** checkbox take effect immediately without re-running the pipeline.

<p align="center">
  <img src="figures/dash_display.png" alt="pysupera-app event display" width="900"/>
</p>

---

### Browser viewers

Three standalone HTML files, one per run mode, that read HDF5 directly in the
browser — no server, no install. Open the file and pick your inputs, or pass
them as URL parameters when the files are served over HTTP.

| run mode | viewer | inputs | URL parameters |
|---|---|---|---|
| EDepSim only | `vis_force.html` | the output | `?file=out_gz.h5` |
| JAXTPC wire | `vis_hits.html` | the output **and** a hits subset | `?out=out_gz.h5&hits=hits_small.h5` |
| JAXTPC pixel | `vis_drift.html` | the output **and** a hits subset | `?out=out_gz.h5&hits=hits_small.h5` |

The viewers read HDF5 through **h5wasm, which decodes gzip only**, so both
inputs have to be prepared first:

```bash
pysupera-repack out.h5 out_gz.h5 -c gzip                  # the pysupera output
pysupera-hits-subset sim_hits_0000.h5 hits_small.h5 -n 3  # JAXTPC modes only
```

`-c gzip` is not optional: without it each dataset keeps its existing filter
(bitshuffle+LZ4 for `points/flat`), which the browser cannot read.
`pysupera-hits-subset` copies the first *n* events of a JAXTPC hits file as
gzip and decodes every CSR entry into one row per hit — `hit_tick`,
`hit_charge` and either `hit_wire` (wire) or `hit_py`/`hit_pz` (pixel) — in
the same order as the file's CSR, so row *k* lines up with entry *k* of the
output's `hit_labels`. It finds planes structurally and copies `config`, so
it needs no flag to tell wire from pixel. `--centres-only` keeps just the
group centres, for a much smaller file when the per-hit rows are not needed.
It reads the pre-format-3 CSR names (`center_*`, `delta_*`, `charges_*`); from a
format 3 hits file it copies only `group_ids`.

The viewers read format 4.x (and `vis_force.html` also 2.x), and refuse a 3.x
output with a note to regenerate it. They take LE from the fragment, as the
format does, and their hover panels show the selected row's kinematics: mass,
kinetic energy at creation and destruction, the start and end positions, and
on an instance row the instance's first and last point with `|p|` and `E`.

#### `vis_force.html` — EDepSim only

One 3-D cloud of `points/flat`. Colour by energy, time, interaction id,
ancestor track id, fragment id, instance id or PDG code, with a selectable
colormap and optional log scale. LE and non-LE points toggle independently,
energy and time thresholds slide, and a bounding box clips the view. An
animation plays the event by time, and an interaction panel and a
force-directed instance-genealogy graph open alongside.

Shortcuts: `c` centre · `a` axes · `s` screenshot · `space` play/pause ·
`r` reset animation · `o` auto-rotate · `i` interaction panel · `g` graph ·
`d` debug log · `?` help.

#### `vis_hits.html` — JAXTPC wire

Left: the 3-D cloud of `points/flat` (3 mm truth voxels). Right: one 2-D
image per `hit_labels/volume{V}/plane{P}` group, stacked in rows — six for a
two-volume, three-plane detector — each wire against drift tick, one pixel per
hit.

**Hover anywhere and the object under the cursor lights up in every view**:
a voxel highlights its hits on all six planes, and a hit highlights its voxels
in 3-D and its hits on the other planes. The link is the label itself — the
voxel's range in `points/flat` and the hit's `instance_id` / `fragment_id` in
`hit_labels` — so the views cannot disagree. Click to pin, as in
`vis_drift.html` (see [Highlighting](#highlighting)).

Colouring, the `highlight` selector, the semantic-type strip, **LE**, **show
≥** and log scale work as in `vis_drift.html` below. The energy ramp and the
**show ≥** cut are one for the voxels (dE, MeV) and one shared by all planes
(hit charge), so the planes compare. Plane headers give the hit count, how
many are shown, the wire and tick range and how many are highlighted. A red
banner appears instead of a wrong picture for a pixel file, an output without
`hit_labels`, a subset without per-hit rows, or labels and hits of different
lengths. **point info** turns the hover panel off.

#### `vis_drift.html` — JAXTPC pixel

Two 3-D panes: the **truth** — `points/flat`, at the true x — on the left, and
the **hits** — every hit of the subset, at the x inferred from its drift tick
assuming t0 at the beam time — on the right. Hit positions come from the
pixel geometry the run records in the output's `pixel_geometry` attribute:

```
x = x_anode − drift_direction · (tick − reference_tick) · mm_per_tick
y = y_min + (py + ½) · pitch        z = z_min + (pz + ½) · pitch
```

so a non-zero t0 shows as a shift along x between the panes. Cameras are
synchronised (rotate, zoom or pan with the arrow keys in either pane) and both
are framed on the union of the two clouds, so a displacement reads as one.

**Hover a point in either pane and its whole object lights up in both**,
everything else fading to an adjustable opacity. The `highlight` selector
chooses what "its object" means — instance, fragment or interaction —
independently of the colour.

| colour by | encoding |
|---|---|
| energy | dE [MeV] on the left, hit charge [ADC] on the right, each with its own ramp; optional log |
| semantic type | the six categorical slots in fixed order; LE points as LE scatter |
| fragment / instance / interaction id | a stable hash, the same in both panes |
| particle type (PDG) | the instance's PDG, fixed hues for the six commonest species |

The semantic-type strip filters classes in and out of both panes, the
**LE** selector shows all points, hides LE or hides non-LE, and a
**show ≥** slider per pane hides the faintest points by percentile, showing
the absolute value it lands on. By default only on-sensor hits are drawn —
the ones the model sees; **off-sensor hits** adds the rest, which carry no
label (`-1`) and are drawn grey.

#### Highlighting

In `vis_drift.html` and `vis_hits.html`:

| | |
|---|---|
| hover | lights the object under the cursor in every view |
| click | pins it; click more to pin several together, click a pinned one to unpin. While anything is pinned, hovering changes nothing |
| `x`, `Esc`, **clear highlight** | unpins everything |
| `h`, **hover highlight** | turns hover highlighting off and on |
| right-drag, shift-drag | pans a 3-D view; zoom with the wheel |
| `p`, **left-drag pans** | makes left-drag pan instead of rotate |
| arrows (shift: faster) | pan the 3-D view under the cursor |
| `c`, **fit** | frames the 3-D view on the event |

A drag never pins, so rotating does not change what is lit.

#### What the energy column holds

In `points/flat` it is always true dE in MeV: with JAXTPC input the stored
points are the true deposits behind the hits, whatever the partitioning ran
on, and the root attribute `points_energy` (`true_dE_MeV`) says so. Measured
charge stays in the JAXTPC hits file, which is where `vis_drift.html` reads
it from. The root attributes `point_source`, `hit_energy` and `hit_x_from`
record what the *partitioning* ran on — for a pixel run, the hits' charge at
nominal x — not what `points/flat` holds; see
[Root attributes](#root-attributes).

---

## Workflow

### Input: the `Particle` object

#### Required attributes

These attributes must always be supplied at construction time and are guaranteed to be set on every `Particle` instance.

| Attribute | Type | Description |
|---|---|---|
| `id` | `int` | Particle index within an event, assigned by the reader: `0 … n-1`, usable as a direct row index. **Not** the Geant4 track ID |
| `geant4_trackid` | `int` | Original Geant4 track ID, kept for provenance and for joining back to the input |
| `parent_id` | `int` | Direct parent's particle index; equals `id` for primary particles |
| `ancestor_id` | `int` | Particle index of the primary ancestor at the root of the shower/track genealogy |
| `pdg` | `int` | PDG Monte Carlo particle code |
| `parent_pdg` | `int` | PDG code of the direct parent particle |
| `process_type` | `InteractionType` | Physics process that created this particle; derived from the raw int stored in `_process_type` |
| `sem_type` | `SemanticType` | High-level semantic category derived automatically at construction (see below) |
| `point_cloud` | `ndarray (N, ≥3)` | 3-D hit positions; columns 0–2 are x, y, z |

#### Optional attributes

These attributes are not required at construction time.  Unset float32 scalars hold `FLOAT_UNSET` (= `np.float32('nan')`); all other unset attributes hold `None`.

| Attribute | Type | Default | Description |
|---|---|---|---|
| `start` | `ndarray (3,) float32` | `None` | Trajectory start position (vertex).  Also accessible as `p.vertex`. |
| `end` | `ndarray (3,) float32` | `None` | Trajectory end position. |
| `momentum_start` | `ndarray (3,) float32` | `None` | 3-momentum at the start vertex (MeV/c). |
| `momentum_end` | `ndarray (3,) float32` | `None` | 3-momentum at the trajectory end (MeV/c). |
| `kinetic_energy_start` | `float32` | `NaN` | Kinetic energy at the start vertex (MeV). |
| `kinetic_energy_end` | `float32` | `NaN` | Kinetic energy at the end of the trajectory (MeV). |
| `mass` | `float32` | `NaN` | Particle rest mass (MeV/c²). |
| `ancestor_pdg` | `int` | `None` | PDG code of the primary (root) ancestor particle. |
| `start_process_id` | `int` | `None` | Geant4/simulation process ID for this particle's creation. |
| `start_subprocess_id` | `int` | `None` | Geant4/simulation sub-process ID for this particle's creation. |
| `start_process_name` | `str` | `None` | Human-readable name of the creation process (e.g. `"eIoni"`). |
| `end_process_id` | `int` | `None` | Geant4/simulation process ID for this particle's termination. |
| `end_subprocess_id` | `int` | `None` | Geant4/simulation sub-process ID for this particle's termination. |
| `end_process_name` | `str` | `None` | Human-readable name of the termination process. |

**Checking whether an optional attribute is set:**

```python
if p.start is not None:              # array / int / str / list check
    print(p.start)

import numpy as np
if not np.isnan(p.kinetic_energy_start):  # float32 scalar check
    print(p.kinetic_energy_start)
```

**`vertex` property** — `p.vertex` is a read/write alias for `p.start`.

#### Semantic types

`sem_type` is derived automatically from `process_type`, `pdg`, `parent_pdg`, and `point_cloud` at construction time via `SetSemanticType`.  Particles with fewer than `min_pc_size` points may be reclassified as `kLEScatter`.  A delta ray so reclassified that ends up in its parent track is written
as `kDelta` again (see [Delta rays merged into their track](#delta-rays-merged-into-their-track)).

A generator primary is never `kLEScatter`: it is `kShower` if it is an
electron, positron or photon and `kTrack` otherwise, whatever its size --
neutrons, nuclei and π0 included, which usually leaves an instance with no
voxels. The
readers take the primaries from the input's primary table
(`reader.primary_key`, `primary/geant4`), not from the process fields, which
Geant4 leaves meaningless for a primary. Geant4 gives exactly these particles
`parent_track_id == -1`, and each event is checked for that. A mismatch is
recorded in the output's `issues/` group, and the run goes on using the
table. Without a table, the parent-less particles are taken as the
primaries.

A Michel electron is an e± from a muon made by a decay, and Geant4 makes
them two ways. A μ⁺ decays (`Decay`, process type 6). A μ⁻ that stops in
argon is captured into a muonic atom, and when it decays in orbit the
electron comes out of `muMinusCaptureAtRest` (hadronic, subtype 151),
typically 0.5 µs after the muon stopped. The EDepSim reader takes every
electron of subtype 151 as a decay. That includes the atomic-cascade
electrons of μ⁻ and π⁻ capture, which are well under 1 MeV. Like every
other type decided by size, a decay electron with a cloud below
`point_cloud_size` is `kLEScatter`, which is where those cascade electrons
go. Before November 2026, the subtype-151 rule required an electron to start
where its parent *started*. A muon's daughter starts where the muon *ended*,
so every μ⁻ Michel was labelled `kShower`.

**Michels from a decay in flight.** What makes a decay electron a Michel
here is what one can see: a muon track that reaches its Bragg peak and an
electron from its end. A muon's decay electron is `kDecay` (so `kMichel`)
only if the muon ended below `reader.michel_max_muon_momentum`, 77 MeV/c by
default, whether Geant4 decayed it at rest or in flight. At 77 MeV/c a muon
in argon loses twice the MIP rate (4.2 MeV/cm against 2.1), and has 25 MeV
of kinetic energy and about 35 mm of track left. A faster muon decays on a
track still at MIP rate, with no Bragg peak, and its electron is an
ordinary one (`kOtherShower`): `kShower`, or `kLEScatter` if small. In
1000 events of the doraemon_2026_1M_lartpc campaign there are 8,469 muon
decay electrons. 12 are from a decay in flight, 2 of them below 77 MeV/c
(muon end momenta 23 and 61 MeV/c) and 10 above (84 to 1159 MeV/c, with
electrons of 19 to 635 MeV). Before November 2026 every muon decay
electron was `kDecay`, and a 250 MeV electron from a muon that still had
77 cm to go was a `kMichel` shower.

So a Michel can carry more energy than a decay at rest gives it. A muon
decaying at 77 MeV/c brings 25 MeV of kinetic energy into the decay, and
the boost lets its electron reach about 103 MeV of kinetic energy, about
50 MeV above the 52.8 MeV endpoint of a free muon at rest. An analysis that
expects the at-rest spectrum should take such a Michel as a decay in
flight. The output shows which it was. A `kMichel` instance row's
`parent_id` is its muon's row (true of every one of the 3,044 Michel
instances in the four 200-event runs checked), and that row's `end_mom` is
the muon's momentum where it decayed: zero for a decay at rest, nonzero for
one in flight. The Michel's own energy is its `start_mom`. Use the muon's
`end_mom`, not the Michel's energy, to tell them apart: a μ⁻ that decays at
rest in orbit of an argon nucleus can give its electron more than 52.8 MeV
(up to 57.5 MeV in these events).

| Value | Meaning |
|---|---|
| `kShower` | EM shower fragment |
| `kTrack` | Charged track |
| `kDelta` | Delta-ray |
| `kMichel` | Michel electron |
| `kLEScatter` | Low-energy scatter product |
| `kUnknown` | Unclassified |

---

### Choosing a reader

Which kind of input a run reads is a Hydra config group, one file per
arrangement, selected with `reader=`:

| `reader=` | input | point cloud |
|---|---|---|
| `edepsim_h5` (default) | EDepSim only | every Geant4 energy-deposit step |
| `jaxtpc_wire` | EDepSim + JAXTPC wire batch | deposits the readout detected |
| `jaxtpc_pixel` | EDepSim + JAXTPC pixel batch (+ sensor file) | the detected image: hits on sensor pixels, the energy the sensors recorded |

A pixel batch is only read as its hits. For either readout the output holds
the true deposits behind the hits in `points/flat` and a label per hit in
`hit_labels/` — see [What the output stores](#what-the-output-stores-jaxtpc-input).

`reader=jaxtpc_pixel` also brings the settings hits need outside the reader
group — `particle.min_pc_size`, `distance_threshold`,
`check_group_ownership` — from
`conf/readout/jaxtpc_pixel.yaml`, loaded after `config.yaml`'s own values; a
command-line flag still wins. `reader.point_source=deposits` is refused.

The two JAXTPC configs inherit `edepsim_h5`, so the dataset keys are written
once, and each adds only what its own arrangement needs — `jaxtpc_wire` has
no `point_source` or pixel-geometry options at all, because a wire plane has
no 3-D image to convert.

Particle metadata (PDG, track IDs, interaction type) always comes from the
EDepSim file at `io.input_path`, whichever reader is selected. The JAXTPC
configs mark their two input paths as required, so selecting one without
them stops the run rather than quietly falling back to reading EDepSim:

```
This reader config is for JAXTPC input and needs reader.jaxtpc_seg_path and
reader.jaxtpc_inst_path.  Pass them on the command line, e.g.
    reader.jaxtpc_seg_path=batch/step/run/name_step_0000_00.h5
    reader.jaxtpc_inst_path=batch/hits/run/name_hits_0000_00.h5
Use reader=edepsim_h5 to read the EDepSim steps directly instead.
```

The full set of config groups is `io`, `reader`, `checker` and `conditions`;
see [Step 0](#step-0--configuration).

### Step 0 — Configuration

`pysupera` uses [Hydra](https://hydra.cc) for configuration.  The default config lives in `pysupera/conf/config.yaml`.

**Key top-level parameters:**

| Key | Default | Description |
|---|---|---|
| `distance_threshold` | `5.2` | Proximity distance *D* in point-cloud coordinate units (6.2 with `reader=jaxtpc_pixel`) |
| `verbose` | `false` | Print per-event detail |
| `report` | `true` | Print end-of-run summary statistics |
| `enable_diagnostics` | `false` | Record every merge decision for inspection |
| `check_particle_tree` | `false` | Validate parent–child consistency before partitioning |
| `checker` | `cpu_single` | Compute backend (config group; override with `checker=cpu_multi` etc.) |

**Particle preprocessing parameters** (`particle.*`):

| Key | Default | Description |
|---|---|---|
| `particle.min_pc_size` | `5` | Occupied voxels below which a particle is `kLEScatter` (63 with `reader=jaxtpc_pixel`); `-1` disables |
| `particle.merge_duplicates` | `true` | Collapse points sharing identical (x,y,z) coordinates; subsumed by the voxelizer when it is on |
| `particle.voxelize.enabled` | `true` | Merge each particle's points on a `voxel_size` grid (3 mm, fixed `origin`) before defragmentation |
| `particle.voxelize.store` | `voxels` | What `points/flat` holds: the voxels, or (`points`) every input point |
| `particle.defragment` | `true` | Split disconnected point-cloud fragments into new `kLEScatter` particles |
| `particle.preprocessor.name` | `scipy` | Defragmentation backend: `scipy`, `gpu`, or `rapids` |

**Programmatic loading** (notebooks, tests):

```python
from hydra import initialize, compose
from pysupera.config import build_conditions, build_checker, configure

with initialize(config_path="pysupera/conf", version_base=None):
    cfg = compose("config", overrides=[
        "checker=cpu_single",
        "distance_threshold=5.0",
        "io.input_path=my_file.h5",
        "io.output_path=out.h5",
    ])

configure(cfg)   # sets module-level defaults (min_pc_size, etc.)
```

---

### Step 1 — Preprocessing

Three stages run before partitioning, in this order, each within one
particle at a time: merge duplicates, voxelization, defragmentation.

#### Merge Duplicates

Collapses points that share identical (x, y, z) positions within each particle's point cloud.  Aggregation: `time = min`, `dE = sum`, `dX = sum`.  Skipped when the voxelizer runs with `voxelize.merge_duplicates: true` (the default), since voxelizing merges them anyway.  Enable with:

```yaml
# config.yaml
particle:
  merge_duplicates: true
```

#### Voxelization

Bins every particle's points on the `particle.voxelize` grid (3 mm cells from
a fixed `origin`) and merges the points sharing a cell: cell centre,
`time = min`, `dE = sum`, `dX = sum`. The voxels are what proximity,
defragmentation and the extent classification see. See
[Voxelization](#voxelization-1) under Algorithms for how it is computed.

#### Defragmentation

A particle's point cloud may be *fragmented* — split into spatially disconnected clusters that should logically belong to the same particle.  The defragmenter runs a connected-components algorithm (eps-ball radius = `distance_threshold`) on each particle's point cloud independently, then detaches small disconnected fragments (size ≤ `min_pc_size`) as new `kLEScatter` particles.  By default only `kShower`, `kDelta`, `kMichel` and `kLEScatter` particles are examined (`preprocessor.sem_types`); tracks are left whole.  A detached piece of a `kTrack`, `kMichel` or `kDelta` particle other than a neutron that touches nothing joins its particle's instance and is not LE (its fragment takes the particle's fragment type); one that proximity absorbed elsewhere stays there.

Enable with:

```yaml
particle:
  defragment: true
  min_pc_size: 5        # voxels; fragments this small become kLEScatter
  preprocessor:
    name: scipy         # choices: scipy (default), gpu, rapids
```

| Backend | Requirement | Best for |
|---|---|---|
| `scipy` | `scipy` | General use; fast early-exit for non-fragmented particles |
| `gpu` | `cupy` | Large point clouds (> `min_pts_for_gpu` points) |
| `rapids` | `cupy` + `cudf` + `cugraph` | Fully GPU, no CPU round-trip |

All backends share the same fast-path early-exit checks (single point, two-point connected, bounding-box diameter ≤ eps) that skip the full CC algorithm for the majority of particles.  The `scipy` backend then clusters all remaining particles of an event in one pass — see [Defragmentation](#defragmentation-1) under Algorithms.

---

### Step 2 — Applying Conditions

A *condition* defines which pairs of particles (or partition representatives) are candidates for merging, and optionally post-filters the proximity-passing pairs.

Each condition implements:

```python
class PartitionConditionBase(ABC):
    def get_candidates(self, partitioner) -> List[Tuple[int, int]]:
        """Particle-level candidate pairs (legacy path)."""
    def post_filter(self, partitioner, touching_pairs) -> List[Tuple[int, int]]:
        """Optional filter after proximity check."""
    def get_rep_candidates(self, partitioner, rep_lookup) -> List[Tuple[int, int]]:
        """Partition-level candidate pairs (incremental path)."""
    def get_unconditional_merges(self, partitioner, rep_lookup) -> List[Tuple[int, int]]:
        """Topology-only merges, no proximity check needed."""
```

Conditions are applied in order.  The recommended order is:

```
PhotonDecay → TouchingEMShower → CombineLEScatters → AbsorbLEScatter
```

See [Conditions Reference](#conditions-reference) for details on each.

---

### Step 3 — Generating Partitions

```python
partitioner = ParticlePartitioner(
    particles          = particles,
    distance_threshold = 5.0,
    backend            = "cpu-single",   # see Compute Backends
    enable_diagnostics = False,
)

# Option A: one condition at a time
partitions = partitioner.partition(condition)

# Option B: all conditions in one converging pass
partitions = partitioner.partition_combined(conditions)
```

`partition` and `partition_combined` both return `List[List[Particle]]`.  Each inner list is one partition; singletons represent unmerged particles.

The default mode is **partition-level proximity** (`partition_level_proximity=True`): proximity is tested between the merged point clouds of whole partitions rather than individual particles, and the algorithm iterates until convergence (at most `max_passes=10` passes; typically 1–2).

---

### Step 4 — Output

```python
from pysupera import open_writer, read_events

# Write events (particles carry updated partition labels)
with open_writer("output.h5") as writer:
    writer.append_event(particles)

# Read events back
with read_events("output.h5") as store:
    for particles in store.iter_events():
        ...
```

---

## Output File Format

`run_pysupera` writes a single HDF5 file. This section describes format
**4.2.0**, recorded in the scalar dataset `format_version`.

4.2.0 changes two things, and adds the root attribute `points_energy`
(see [Root attributes](#root-attributes)):

- **A particle's `id` is its row within the event**, so every id —
  `parent_id`, `frag_id`, `inst_id`, the `hit_labels` and `groups` ids —
  indexes the event's rows directly (see [ID conventions](#id-conventions)).
  In 4.1 and earlier an id was the particle's index in the full particle
  list, not a row; read those files through a `{id: row}` map, which works
  for 4.2 files too.
- **Fragments get `first_*` / `last_*` too.** A fragment row that heads no
  instance now holds its fragment's, made by the same rules; an instance row
  still holds its instance's. Before, only instance rows had them (see
  [Kinematics](#kinematics)).

4.1.0 adds, without changing anything else, where each event came from and its
identity (see [Inputs and event identity](#inputs-and-event-identity)); 4.0.0
files read as before.

4.0.0 changed two things, and 3.x files are no longer read — regenerate them:

- **LE is decided per fragment.** A point is LE when its fragment is a
  `kLEScatter` fragment: a blob with no trajectory. A low-energy scatter
  that `AbsorbLEScatter` merged into a track or shower fragment is part of
  that trajectory and is *not* LE, although its own `sem_type` stays
  `kLEScatter`. An LE fragment grouped into an instance through parentage
  stays LE. This applies to `points/flat`, `hit_labels/*/is_le` and
  `groups/is_le` alike.
- **A shower starts at the pair production.** `PhotonDecay` merges only the
  e⁺e⁻ a photon converted into, not its Compton electrons or photoelectron,
  which stay their own particles. Those join a shower *instance* only when
  their photon is itself inside a shower; a top-level photon's are their own
  instances. LE fragments can join a shower instance but never head one.
  Together these make proximity the only way an LE particle enters a non-LE
  fragment, which is what lets a fragment be wholly LE or not. On the sample
  data LE is 22–29% of points and 6–8% of the energy (3.3.0: 35–43% of
  points, most of it Compton blobs merged into photon fragments).
- **Low-energy pieces go where they came from.** `AbsorbLEScatter` absorbs an
  LE particle touching several things into its nearest ancestor among them,
  so a delta ray goes to its track. A stand-alone piece that
  defragmentation cut off a `kTrack`, `kMichel` or `kDelta` particle joins
  that particle's instance and is not LE. Optionally, a delta ray that
  never gets far from its track joins it too (see
  [`delta_min_standoff`](#delta-rays-the-track-hides--delta_min_standoff)).
- **Kinematics.** Every row carries its Geant4 particle's `mass` and
  creation and destruction position and 4-momentum; every instance row also
  its instance's first and last point, made from the deposits it collected.
  All float64 (see [Kinematics](#kinematics)).

With LE per fragment a fragment is one run, so `frag_pc_le_start/end` are
gone, and an instance is three fenceposts, `inst_pc_start ≤
inst_pc_le_start ≤ inst_pc_end`, so `inst_pc_le_end` is gone and
**`inst_pc_end` now ends the whole instance** (in 3.x it ended the non-LE
run).

3.3.0 reshaped JAXTPC output. `points/flat` now holds the true energy
deposits behind the hits (see [What the output stores](#what-the-output-stores-jaxtpc-input)),
with direction and momentum, and names its columns in `points/columns`; the
hits stay in the JAXTPC hits file, labelled per hit in `hit_labels/`.
`truth/`, `points/hit_index` and `points/true_x_shift` are gone, and fragment
rows name their instance (`frag_inst_id`).
3.1.0 renamed columns for a consistent `<level>_` prefix and added the true
Geant4 parent.  3.0.0 replaced the three parallel
particle tables of 2.x with **one** table and
stores each point **once**. On a two-event file that is 6.4 MiB → 1.7 MiB.

### Label layout — `io.layout=label`

One `entry_NNNNNN` per event with `particles/` and `interactions/` (the columns
below, without `pc_*`) and, per `volume_N`, `fragment_id` and `is_le`, where row
g-1 is group g. The float64 columns (`mass` and the kinematics vectors) are
float32. There are no points or hit labels, and `events/` has no `offsets`.
`geant4_trackid` and `geant4_parent_trackid` are written as `track_id` and
`parent_track_id`: they are the mctruth particle row (the step file's `track_id`),
not Geant4's track id. When the inputs carry `/dprod/events`, each `entry_NNNNNN`
has the dprod `event_id`, `job_id` and `job_event` as attributes. Every dataset is
Blosc-zstd (`io.compression` does not apply), so readers need `import hdf5plugin`.

Format 3 inputs (step, mctruth, hits and step_deposit files): `io.input_path` is the
mctruth file, `reader.jaxtpc_seg_path` the step file, `reader.jaxtpc_inst_path` the
hits file and `reader.jaxtpc_step_deposit_path` the step_deposit file. The groups
are the simulation's, read from `step_deposit` (`group_runs` over its `step_index`
rows); a group's track is its first step's.

### Layout

```
format_version   scalar str   "4.2.0"
n_events         scalar int64
events/offsets   (n_events+1,) int64   particle rows per event
events/input, input_event, jaxtpc_entry  where each event came from    } 4.1;
inputs/          the input files                                     } see
events/event_id, job_id, job_event  the event's identity (dprod)     } below
points/offsets   (n_events+1,) int64   point rows per event
inter/offsets    (n_events+1,) int64   interaction rows per event
points/flat      (N, C) float32        one row per voxel (or deposit)
points/columns   (C,) str              its column names
particles/<col>  (M,)
particles/<kin>  (M, 4) float64       kinematics; see below
inter/<col>      (K,)
groups/          JAXTPC group -> owning fragment            } JAXTPC
hit_labels/volume{V}/plane{P}/  per hit of that plane       } input
issues/          what the run noticed but did not stop for; see below
(root attrs)     how the file was made; see Root attributes below
```

Everything is concatenated across events with CSR fenceposts: event *i*
occupies rows `offsets[i] : offsets[i+1]`.

#### Root attributes

HDF5 attributes on the file's root group, not datasets, so a listing of the
groups does not show them: read them with `dict(f.attrs)` in h5py, or
`h5dump -A -g / out.h5`. Each says what it describes. **Those marked
*partitioning* describe the cloud the merges and clustering ran on, not
`points/flat`**: with pixel hits the partitioning runs on the hits' charge,
but the points stored are the true deposits behind them.

| attribute | describes | values |
|---|---|---|
| `points_energy` | `points/flat` | `true_dE_MeV`: the `dE` column is true deposited energy in MeV (written from 4.2.0; files from 3.3.0 on hold the same, unstated) |
| `store` | `points/flat` | `voxels`: a row is one particle's voxel; `points`: a row is one deposit |
| `voxel_size` | `points/flat` | voxel pitch in mm, with `store=voxels` |
| `energy_mantissa_bits` | `points/flat` | float32 mantissa bits the `dE` column was rounded to; absent means exact |
| `kinematics_steps` | particles' `first_*` / `last_*` | `visible` (steps the readout saw, JAXTPC) or `all` (plain EDepSim); see [Kinematics](#kinematics) |
| `point_source` | partitioning | `deposits` (true deposits) or `hits` (pixel hits) |
| `hit_energy` | partitioning, `point_source=hits` | `charge` (measured, bipolar) or `true_de`; see [`reader.hit_energy`](#the-energy-column--readerhit_energy) |
| `hit_x_from` | partitioning, `point_source=hits` | `nominal` (x from the drift tick, t0 at the beam time) or `true_t0`; see [`reader.hit_x_from`](#the-drift-coordinate--readerhit_x_from) |
| `readout_type` | `hit_labels/` | `pixel` or `wire`: the JAXTPC readout whose hits are labelled |
| `pixel_geometry` | `hit_labels/` | JSON, one entry per volume: the anode, pitch, drift velocity and tick the hits were placed with; `vis_drift.html` uses it |
| `n_issues` | `issues/` | rows in `issues/`; per code in `issues.attrs["n_<name>"]` |

Attributes that do not apply to a run are not written: a plain EDepSim run
has no `hit_*`, `readout_type` or `pixel_geometry`.

Every dataset is plain HDF5 — no pysupera code is needed to read it. The
compression filters (LZ4, and bitshuffle+LZ4 for `points/flat` and
`hit_labels/`) are recorded in the file and applied by HDF5 on read; they
need the filter plugin, so `import hdf5plugin` before `h5py.File(...)` (or
set `HDF5_PLUGIN_PATH` for `h5dump` / HDFView).

```python
import hdf5plugin, h5py
with h5py.File("out.h5") as f:
    pts  = f["points/flat"][:]                         # (N, C) float32
    cols = [c.decode() for c in f["points/columns"]]   # what each column is
```

How `points/flat` is stored is set by `io.points`: chunks one column wide
(each quantity compresses on its own) and bitshuffle+LZ4. The energy column
can be rounded to `io.points.energy_mantissa_bits` float32 mantissa bits
(null, the default, keeps it exact); the values stay ordinary float32, and
the root attribute of the same name records the choice.

### Point ordering, and why it matters

Points are ordered by

```
interaction  >  instance  >  is_LE  >  fragment  >  particle
```

Three consequences follow, and between them they replace everything 2.x needed
per-point group labels for:

1. **An instance's points are one contiguous block**, its non-LE fragments
   followed by its LE fragments. All three useful queries are single slices.
2. **A fragment's points are one run.** A fragment is wholly LE or wholly
   not, so it sits entirely on one side of its instance's split.
3. **LE-ness is positional**, so no per-point label is stored. A point is LE
   precisely when its fragment's `frag_sem_type` is `kLEScatter` — inside a
   written instance, when its index is in `[inst_pc_le_start, inst_pc_end)`.

The ordering is chosen for the query panoptic-segmentation training issues most
often — "the non-LE voxels of instance X" — which is a plain slice rather than
a mask over the instance's points.

The interaction a point sorts under is its **group's**: that of the instance
(or, for an unwritten instance, the fragment) representative owning it. The
two differ only when a proximity merge — `AbsorbLEScatter` or
`CombineLEScatters` — takes a particle from one interaction into a
representative from another. The absorber is then the representative: the
points become its fragment's, instance's and interaction's, stored in one
block, while the absorbed particle keeps its own identity — its row sits with,
and carries, its original interaction. So the particle rows are ordered by
their own interaction, and an interaction's `part_*` and `pc_*` ranges are
each contiguous.

Every range is checked when it is written: each must hold exactly its members'
own points, or `build_layout` raises `LayoutError`. `pysupera.io_v3.check_ranges`
looks for the symptom in an existing file — fragment or instance slices that
overlap — which is how files written before that check can be screened.

### Reading points

```python
from pysupera.io_v3 import read_events_v3

with read_events_v3("out.h5") as store:
    v = store[0]                                   # column dict + points
    for r in np.flatnonzero(v.is_instance):
        non_le = v.points_of(r, "inst", le=False)  # one slice
        le     = v.points_of(r, "inst", le=True)   # one slice
        both   = v.points_of(r, "inst")            # one slice
        vtx    = v.interaction_of(r)
```

For a label per point, use the group ranges — never `pc_start`/`pc_end`,
which say which *particle* deposited a point:

```python
frag = v.group_of_points("frag")              # fragment id per point, -1 if none
inst = v.group_of_points("inst")              # instance id per point
le   = v.is_le_point()                        # bool per point
```

Equivalently, by hand:

```python
non_le = v.points[v["inst_pc_start"][r]    : v["inst_pc_le_start"][r]]
le     = v.points[v["inst_pc_le_start"][r] : v["inst_pc_end"][r]]
whole  = v.points[v["inst_pc_start"][r]    : v["inst_pc_end"][r]]

frag   = v.points[v["frag_pc_start"][r]    : v["frag_pc_end"][r]]
```

`-1` marks a group with no points; an empty side of an instance is two equal
fenceposts.

### Which particles are stored

About 9% of them. A particle gets a row if it

1. **represents a fragment or instance that carries points**, or
2. **is an instance representative**, or
3. **lies on the ancestry of one**, including point-less links such as a π⁰
   between its two photons.
4. **is a delta ray merged into its track**, by either rule (see
   [Delta rays merged into their track](#delta-rays-merged-into-their-track)).

Merged shower members get no row — an instance is one object, and its
constituents are not individually addressable. **Every point is still stored**
regardless: a group's points are its members', whether or not those members
have rows, and no point is unreachable from some stored row.

#### Delta rays merged into their track

A delta ray whose points end up in its parent track's fragment is part of the
track's picture: the points are the track's, and not LE. Two rules put it
there. In every mode, one smaller than `min_pc_size` is typed `kLEScatter`
and `AbsorbLEScatter` merges it into the track it touches. With pixel hits,
`delta_min_standoff` also merges one that never gets far from the track (see
[below](#delta-rays-the-track-hides--delta_min_standoff)). Either way the
delta ray keeps a row, written as **`sem_type == kDelta`**, so
`sem_type == kDelta` selects the delta rays with their own instance and those
in their track alike. A merged one heads no
group (`frag_id`/`inst_id` −1); its own `pc_start`/`pc_end` lie inside its
track's fragment range, and its steps do not count toward the track
instance's `first_*`/`last_*`. A row whose `inst_id` is its own `id` is a
delta ray with its own instance. A delta ray merged into anything else, or
left as an LE blob, stays `kLEScatter` as before.

These rows add 5% (edepsim) to 9% (pixel) to the particle table, about 490
and 340 delta rays an event on `sdf_data_03`, and change nothing else: the
points, groups, hit labels and instance kinematics are identical with and
without them.

### Particle columns

| Column | dtype | Meaning |
|---|---|---|
| `id` | int32 | this particle's **row within its event** (4.2); every `*_id` below indexes rows the same way |
| `geant4_trackid` | int32 | original Geant4 track ID (provenance) |
| `geant4_parent_trackid` | int32 | track ID of the **true** direct parent; `-1` for a primary |
| `geant4_parent_pdg` | int32 | PDG of that true parent; `-1` for a primary |
| `parent_id` | int32 | nearest **stored** ancestor; `== id` marks a primary |
| `ancestor_id` | int32 | the primary this particle descends from |
| `pdg`, `parent_pdg` | int32 | PDG codes |
| `interaction_id` | int32 | row index into this event's `inter/` slice |
| `interaction_type` | int32 | `InteractionType` enum |
| `sem_type` | int8 | this particle's own classification |
| `pc_start`, `pc_end` | int64 | this particle's own points |
| `frag_id` | int32 | representative's `id`; `== id` marks a fragment, `-1` none |
| `frag_sem_type` | int8 | the fragment's classification |
| `frag_pc_start/end` | int64 | the fragment's points; LE iff `frag_sem_type` is `kLEScatter` |
| `frag_merge_count` | int32 | Geant4 particles merged into the fragment |
| `frag_parent_id` | int32 | nearest ancestor fragment; `== id` if none |
| `frag_inst_id` | int32 | on a fragment row, the instance it belongs to; -1 elsewhere or when that instance is not written |
| `inst_id` | int32 | representative's `id`; `== id` marks an instance |
| `inst_sem_type` | int8 | the instance's classification |
| `inst_pc_start`, `inst_pc_le_start`, `inst_pc_end` | int64 | the instance's points: non-LE in `[start, le_start)`, LE in `[le_start, end)` |
| `inst_merge_count` | int32 | Geant4 particles merged into the instance |
| `inst_parent_id` | int32 | nearest ancestor instance; `== id` if none |
| `mass` | float64 | rest mass [MeV/c²] |
| `start_pos`, `start_mom` | float64 (M, 4) | at creation |
| `first_pos`, `first_mom` | float64 (M, 4) | group rows: the start of the group's first counted step — the instance's on an instance row, the fragment's on any other fragment row |
| `last_pos`, `last_mom` | float64 (M, 4) | group rows: the end of its last counted step; NaN for a shower |
| `end_pos`, `end_mom` | float64 (M, 4) | at destruction |

A particle carries up to three classifications — its own, its fragment's and
its instance's — because merging reclassifies. A `kLEScatter` particle that
`absorb_le_scatter` folded into a track keeps `sem_type == kLEScatter`, but
its points are the track fragment's and not LE.

### Kinematics

`*_pos` is `[x, y, z, t]` in mm and ns; `*_mom` is `[px, py, pz, E]` in MeV
with **E the total energy**, so KE is `E − mass`. NaN where unknown.

**`mass`, `start_*`, `end_*`** describe the row's own Geant4 particle, joined
on `geant4_trackid`: the pieces defragmentation splits off one track all
carry that track's values. They come from `particle/geant4` (`x…ke`,
`end_x…end_ke`), with one correction: Geant4 records a converting photon's
end momentum as zero (its state after it was killed), so `end_mom` is set to
its momentum just before converting — the start momentum less what its
Compton electrons carried off, energy likewise. That is exact up to binding
energy; Rayleigh scattering leaves no secondary and is not accounted for.

**`first_*`, `last_*`** describe a *group* — what a model is asked to
reconstruct, as drawn. A row heading an instance holds its instance's; any
other fragment row holds its fragment's (4.2); every other row has NaN. One
set of columns serves both levels because an instance's head fragment is
the whole instance unless the instance holds other non-LE fragments. Where
it does, the head fragment's own values are not stored. On 30 pixel events
that changes `last_*` for 41% of Michel instances and 3% of delta-ray
instances, which have brems showers (median 26 and 24 cm), and `first_*`
for 2% of showers whose head fragment the readout did not see; tracks and
LE blobs never differ. Filling the fragment rows costs space: on 200 events
the output grows 17% with pixel hits and 47% with EDepSim deposits, since
those rows held NaN before (which compresses to nearly nothing), and 96% of
them are LE blobs. The rows themselves are the same. They are made after the groups exist, from the
deposits the group collected ([`pysupera.kinematics`](pysupera/kinematics.py);
"instance" below stands for either):

- Each Geant4 step goes to the particle holding its deposit: through the
  voxel map with plain EDepSim, through its segment's group with JAXTPC —
  where the truth cloud puts it. So steps follow their deposits through
  defragmentation, absorption and shower merging, as the points do.
- Only *counted* steps are used — the root attribute `kinematics_steps`:
  `visible` with JAXTPC (the step's group left an entry on a readout plane),
  `all` with plain EDepSim — and of those only the steps of a Geant4 particle
  that has a non-LE member in the instance. A blob absorbed from an
  unrelated particle is part of the picture but not of the trajectory, and
  can be later than all of it. A photon's conversion pair counts as non-LE
  however small its clouds: it is the shower's start. An instance with no
  non-LE member, or whose non-LE members left no counted step, uses all its
  steps.
- `first` is the start of the earliest such step, `last` the end of the
  latest. A step record holds its **midpoint** (on the sample data a
  particle's first step sits half a `dx` from its creation point: median
  residual 0.0005 mm against 0.097 mm for the start-of-step reading), so the
  position moves `dx/2` along the step's direction, as if it were straight,
  and `t` by the matching `dx/2 / (βc)`. The momentum is the step's own `|p|`
  along its direction, with the mass of the particle that made the step — so
  `first_mom`'s E can be below the row's own `mass`.
- A **`kShower`** instance has no well-defined last point: `last_*` is NaN.
  When a photon heads it and its pair made the first counted step,
  `first_mom` is the pair's summed creation momentum: the photon's energy
  exactly, and its direction up to the nucleus's recoil (median 0.5 MeV). It
  then differs from the photon's `end_mom` by that recoil. When the readout
  missed the pair, the first point is on a later product and `first_mom` is
  that step's.
- `first_pos` can be far from `start_pos`: a photon deposits only once it
  converts, and a particle the readout did not see at first is first seen
  later.

All float64, although the input is float32, so that `E − mass` keeps a slow
nucleus's kinetic energy: a float32 E for ⁴⁰Ar resolves only ~2 keV.

### Interaction columns

| Column | dtype | Meaning |
|---|---|---|
| `interaction_id` | int32 | this table's own dense index — the value particles carry |
| `vertex_id` | int32 | the row this interaction had in the **input** vertex list |
| `x`, `y`, `z`, `time` | float32 | vertex position and time |
| `energy_sum`, `ke_sum` | float32 | vertex totals, copied from EDepSim |
| `reaction` | str | generator reaction label, copied from EDepSim |
| `part_start`, `part_end` | int32 | its particle rows |
| `pc_start`, `pc_end` | int64 | its points |

Interactions that no stored particle references are dropped and the survivors
renumbered. `interaction_id` is the index after renumbering, which is what a
particle's `interaction_id` refers to; `vertex_id` is the link back to the
input file, and is what survives the renumbering.

### Enumerating levels

A representative names itself, so each level is one comparison:

```python
fragments = v["frag_id"] == v["id"]
instances = v["inst_id"] == v["id"]
```

`-1` means the particle heads no group at that level. `inst_id == -1` is normal:
under `instance_output=traceable` (the default) an instance that nothing
visible depends on is dropped, so its members belong to no written instance.

### Identifying primaries

A **primary** is a Geant4 primary: a particle the generator handed to
Geant4 (`primary/geant4` in the input), for a neutrino event the particles
leaving the vertex. The test is

```python
primaries = v["parent_id"] == v["id"]
```

and it holds whatever was filtered: a row is self-parented if and only if it
is a Geant4 primary. Most particles get no row, and `parent_id` skips to the
nearest one that does, but the file always holds each row's Geant4 primary,
so a removed parent never makes a secondary look primary. Two other columns
give the same rows and need not be checked separately: `geant4_parent_trackid
== -1`, and, on instance rows, `inst_parent_id == id` (every stored primary
heads an instance). A primary none of whose descendants left a visible point
has no row: 10,253 of the 11,218 primaries in 200 events of
`edepsim_j004541` are written.

**Neutral pions are primaries; their photons are not.** A π0 decays before
it deposits anything, yet it is stored: a row, heading an instance with no
points, whose decay photons point to it through both `parent_id` and
`inst_parent_id`. In those 200 events, 1,067 π0 rows (859 primaries, the rest
made in secondary hadron interactions) are parents of 1,798 photon
instances. This differs from PILArNet, which stored no π0 and flagged its
decay photons as primaries. To get those photons here, ask for a photon
whose parent is a primary π0:

```python
par = v["parent_id"]
pi0_photons = ((v["pdg"] == 22) & (v["pdg"][par] == 111)
               & (v["parent_id"][par] == par))
```

### ID conventions

1. **`id` is the particle's row within its event** (4.2). An event's rows
   have ids `0 … n-1` in order, so an id indexes the event's rows directly:

   ```python
   v["pdg"][v["parent_id"]]       # every row's parent's pdg
   ```

   The same holds for `parent_id`, `ancestor_id`, `frag_id`, `inst_id`,
   `frag_parent_id`, `inst_parent_id`, `frag_inst_id`, and for the
   `fragment_id` / `instance_id` of `hit_labels` and `groups/fragment_id`:
   each is a row of the same event, or `-1`. In a raw h5py read the row is
   `events/offsets[ev] + id`.

   **`id` is pysupera's, not Geant4's.** Only the particles worth keeping are
   written — a fraction of them — and they are numbered once chosen, so
   the ids say nothing about the input. Geant4's track ID is kept in
   `geant4_trackid`. **Join back to the input on `geant4_trackid`, never on
   `id`.**

   Files before 4.2 numbered the event's *full* particle list instead, so
   their ids were not rows: a 2,902-row event had ids up to 21,254, unsorted.
   Read them through a map, which works for 4.2 files as well:

   ```python
   row_of = {int(i): k for k, i in enumerate(v["id"])}
   k = row_of[some_id]
   ```

2. **`geant4_trackid` is one-to-many.** Defragmentation splits a particle whose
   point cloud falls into disconnected pieces into several pysupera particles,
   and they all inherit the track they came from. `id` distinguishes them.

3. **Walking `parent_id` always terminates inside the file.** Because most
   particles have no row, `parent_id` points at the nearest *stored* ancestor.
   Every row's Geant4 primary is stored, so the walk ends on it, and
   `ancestor_id`, derived from that same redirected chain, names it (see
   [Identifying primaries](#identifying-primaries)).

**One asymmetry:** ids are per-event, but point ranges are stored *absolute*
into `points/flat`, so a whole-file reader slices with no arithmetic.
`EventStoreV3` rebases them on read, so inside an `EventView` everything shares
one origin and `v["pc_start"]` indexes `v.points` directly. Only raw h5py
readers see the absolute form.

### Point columns

`points/columns` names them. The first six are common to every run; JAXTPC
runs add three:

```
EDepSim only   0:x  1:y  2:z  3:time  4:dE  5:dX
JAXTPC         0:x  1:y  2:z  3:t     4:dE  5:dX  6:theta  7:phi  8:p
```

Units are mm, µs, MeV, cm, rad and MeV/c. theta and phi are the step
direction (theta from the z axis) and p the momentum magnitude, taken from
the earliest step in the voxel — the particle entering the cell.

Every merge stage operates within a single particle, so `dE` and `dX` both
sum over a particle-voxel and **dE/dX is column 4 / column 5**, exactly.
Guard against `dX == 0`: EDepSim writes zero-length steps, a few percent of
voxels.

### Wire and pixel readout

JAXTPC simulates the two LArTPC readout geometries, and pysupera reads both
through the same code path:

| | wire | pixel |
|---|---|---|
| plane subgroups per volume | `U`, `V`, `Y` | `Pixel` |
| what one hit records | a wire and a drift tick | two pixel indices and a drift tick |
| hit centres in the hits file | `center_wires`, `center_times` (format 3: `group_center_wire`, `group_center_time`) | `center_py`, `center_pz`, `center_times` (format 3: `group_center_py`, `group_center_pz`, `group_center_time`) |
| the image it forms | three 2-D projections | one natively 3-D image |

**Nothing in the reader branches on this, and that is the point.** Visibility
is a question about a *group* — JAXTPC's cluster of energy deposits — and a
group is above threshold or it is not, regardless of how the readout that saw
it was arranged. The filter reads `group_ids` and never looks at a hit
centre. `reader=` selects the kind of input — see
[Choosing a reader](#choosing-a-reader).

The run banner prints which one it found (`[run]   readout : pixel`), read
from the hits file's `config/readout_type`. A file without that attribute
predates it and is wire — the same assumption JAXTPC's own loader makes.
Plane subgroups are discovered structurally rather than by name, so a
geometry neither project has named yet still resolves.

What *does* differ is anything that draws hits: see
[`vis_hits.html`](#vis_hitshtml--jaxtpc-wire) and
[`vis_drift.html`](#vis_drifthtml--jaxtpc-pixel) for the two readouts, and `pysupera-hits-subset` for the centres each keeps.

```python
from pysupera.readers import read_readout_type
import h5py
with h5py.File("hits.h5") as f:
    print(read_readout_type(f))          # 'wire' or 'pixel'
```

### Wire deposits and pixel hits

What the partitioning runs on follows the readout: a wire batch is read as
the truth deposits its hits select, a pixel batch as its detected hits. The
rest of the pipeline — defragmentation, proximity, conditions, partitioning
— is identical; only its input differs. What is *written* is the same for
both — see [What the output stores](#what-the-output-stores-jaxtpc-input).

| | wire (`reader=jaxtpc_wire`) | pixel (`reader=jaxtpc_pixel`) |
|---|---|---|
| partitioned on | the Geant4 deposits the readout detected | the detected hits: shares of sensor pixels |
| geometry | truth geometry; the readout only selects | the detected image |
| carries | thresholding | pixelation, diffusion, threshold, drift-time ambiguity |
| why | a wire plane has no 3-D image to convert | the pixel readout is a 3-D image |

Each hit still has exactly one Geant4 particle: a CSR entry belongs to one
group, and `group_to_track` gives each group one track. No nearest-neighbour
matching is involved.

```bash
run_pysupera reader=jaxtpc_pixel \
    io.input_path=edepsim.h5 io.output_path=out_hits.h5 \
    reader.jaxtpc_seg_path=batch/step/run/name_step_0000_00.h5 \
    reader.jaxtpc_inst_path=batch/hits/run/name_hits_0000_00.h5 \
    reader.jaxtpc_sensor_path=batch/sensor/run/name_sensor_0000_00.h5
```

Only the file paths go on the command line: the pixel geometry is defaulted
in the reader config, and the settings that cut across config groups come
with the reader (see [Choosing a reader](#choosing-a-reader)). Any flag
still overrides them. `preset=cubic_pixel_hits` is kept as an alias for
`reader=jaxtpc_pixel`, so existing command lines work.

#### Which pixels: the sensor image

The hits file is the sensor image split by group — summed over groups, a
pixel's hit charge is its sensor value. But a JAXTPC before format 3 thresholds
the *sum* (`threshold_adc`, 7 ADC here) and keeps every group's share regardless,
so about half the pixels in such a hits file are ones the sensor never recorded.
A format 3 hits file stores entries only on sensor pixels and not every entry of
a pixel (JAXTPC `production/save.py:select_hits`), so there the mask removes
almost nothing and a pixel's stored entries need not sum to its sensor value.
Hit mode therefore keeps a hit only on a pixel the sensor file holds, which
makes the labelled cloud cover the model's input image exactly: every
sensor pixel gets a label and no other pixel does. The run summary reports
both sides (`Off the sensor image`, and `Sensor pixels left unlabelled` if
any are). This is why `reader.jaxtpc_sensor_path` is required with
`point_source=hits`, and why it must come from the same JAXTPC run as the
hits file — the reader checks.

Several groups can share a pixel, so a sensor pixel carries on average about
eight hits, one per group share; the mask removes only 14% of the hit
entries, since the pixels it drops are the faint ones with few shares. Those
are the hits `hit_labels/` marks `on_sensor = false` and labels -1.

`reader.hit_charge_threshold` (per share, in the hits file's charge unit: ADC
before format 3, electron/µs in format 3) defaults to 0. It is applied
after the mask, so any positive value leaves on-sensor hits unlabelled —
which the writer refuses.

A hits file written by a JAXTPC with a uint8 `group_sizes` is refused: a
group of more than 255 entries wrapped, and every later group on its plane
decodes at the wrong pixels. Regenerate such a batch.

`particle.min_pc_size` for hit mode is **63** in the preset. It was fitted on
the sensor-masked hits of a 10-event batch: each EDepSim particle's LE-ness
from its hits, against the same particle's from truth deposits at the
default 5.

| `min_pc_size` (hits) | 13 | 40 | 60 | **63** | 85 | 150 |
|---|---|---|---|---|---|---|
| agrees with truth@5 | 86.6% | 95.2% | 99.2% | **99.26%** | 98.7% | 97.5% |

The per-event best ranged 58–70. The fit is at reader level, where each
particle is classified once; defragmentation also uses the value, to decide
which split-off pieces become LE, and that use was not tuned separately.

### What the output stores (JAXTPC input)

Wire and pixel output have the same shape: the true energy deposits behind
the hits, organised by pysupera particle, and a label for every hit.

**`points/flat` — the true deposits.** Every Geant4 segment whose JAXTPC
group left hits, given to the particle owning that group — exactly, through
its deposits, for wire; by the majority of its hits for pixel. The values come
from the EDepSim step each segment was made from, at full precision:

| column | unit | per 3 mm voxel (`particle.voxelize.store=voxels`, default) |
|---|---|---|
| x, y, z | mm | cell centre |
| t | µs | earliest step |
| dE | MeV | summed |
| dX | cm | summed |
| theta, phi | rad | earliest step — direction, theta from the z axis |
| p | MeV/c | earliest step — momentum magnitude |

`particle.voxelize.store=points` writes every segment instead. The grid is
`particle.voxelize.voxel_size` / `origin`, the one that also drives proximity
and the extent classification. All the particle ranges (`pc_*`, `frag_pc_*`,
`inst_pc_*`, LE split) index these rows, so a fragment's or instance's true
deposits are one slice. Segments whose group left no hits — with pixel, no
hit on the sensor image — are not stored; most of that is charge that arrived
after the readout window closed.

**`hit_labels/` — one label per hit, aligned with the JAXTPC hits file.**
A *hit* is one entry of a plane's CSR in the hits file: one sample, a pixel
(or wire) and a tick with its charge — for pixel, an entry of
`Pixel/charges_i16` (format 3: `Pixel/charge`). For every plane of every volume, entry *k* labels CSR
entry *k* of that plane in the hits file (`entry_N/volume_V/<source>`, with
`N` = `events/jaxtpc_entry[ev]`), so a loader reads hits and labels with the
same index:

```
hit_labels/volume{V}/plane{P}/        attrs: source ("U", "V", "Y" or "Pixel")
    fragment_id   int32   the fragment row the hit belongs to; -1 untraced
    instance_id   int32   the instance row; -1 untraced
    is_le         bool    the hit's fragment is a kLEScatter fragment
    on_sensor     bool    pixel only: its pixel is in the sensor image
    offsets       int64   per-event fenceposts
```

`P` is JAXTPC's plane index (U, V, Y = 0, 1, 2; a pixel readout has one).
For wire every hit is labelled by its group's owner. For pixel each hit is
labelled by the particle it was partitioned into, and exactly the hits off
the sensor image are -1 — checked when the file is written. A fragment row's
`frag_inst_id` names its instance, so hit → fragment → instance needs no
point ranges; every fragment and instance a hit names has a row.

```python
with read_events_v3("out.h5") as store:
    labels = store.hit_labels(0)     # {(volume, plane): {name: array}}
    frag = labels[(0, 1)]["fragment_id"]   # volume 0, plane V
```

| per 10 events (sample batch, default LZ4) | pixel | wire |
|---|---|---|
| `points/flat` (3 mm voxels, 9 columns) | 3.8 MB (177k voxels) | 5.7 MB (270k voxels) |
| `hit_labels/` | 11.1 MB (28.9M hits) | 2.2 MB (16.8M hits) |
| `groups/` | 0.5 MB | 0.7 MB |
| whole file | 16.3 MB | 9.7 MB |

The 10-event pixel run labels 24.9M of the 28.9M hits (86.1%); the rest are
exactly the hits off the sensor image.

#### The drift coordinate — `reader.hit_x_from`

This and the next few settings shape the cloud a pixel run *partitions*; none
of them changes what is stored, since `points/flat` holds the true deposits
at their true positions. `vis_drift.html` computes the nominal x of every hit
itself, from the `pixel_geometry` root attribute the run writes.

`y` and `z` are pure geometry and invert exactly, to half a pixel. `x` is
drift time, and a tick counts from the start of the readout window — so it
measures `t_drift + t0`, and `t0` is precisely what a real detector has to
determine separately. Writing `T` for the time a hit's tick stands for,

```
T = (tick − reference_tick) · time_step
```

| | `nominal` (default) | `true_t0` |
|---|---|---|
| x | `x_anode ∓ T · v` | `x_anode ∓ (T − t0) · v` |
| assumes | the interaction happened at the beam time | perfect knowledge of `t0` |
| median distance to the truth cloud | 268 mm | **5.8 mm** (≈ one pixel) |
| isolates | nothing — the full effect | pixelation, diffusion, threshold |

`nominal` is what a detector can actually do. Its x is offset from the true x
by exactly `drift_direction · v · t0` — the interaction's own Geant4 time
turned into a displacement. Measured on the 10-event batch this was developed
against: `t0` is constant within an interaction (median spread 0.000 μs, max
0.531 μs → 0.85 mm) and differs *across* the interactions of one event by up
to 1094 μs → **175 cm**. So `nominal` is a rigid translation per interaction:
each keeps its own shape to sub-mm while whole interactions slide past one
another. `true_t0` puts the real `t0` back and reproduces truth `x` to
~0.3 mm, keeping every other detector effect.

#### The reference tick — `reader.hit_reference_tick`

The tick at which a deposit sitting on the anode at Geant4 `t = 0` is
recorded: the anchor the whole drift coordinate hangs from. It is kept
separate from the anode because **a fit cannot tell the two apart** — the
fitted intercept is `x_anode + drift_direction · mm_per_tick ·
reference_tick`. So the anode is taken from the volume's stated extent
(`config/volume_ranges`, which is geometry and not in doubt) and the
reference tick is stated too: `reader.hit_reference_tick`, or, when it is not
set, the hits file's pre-window (`pre_window_us / time_step_us`, format 3) or
0. The tick the data implies is reported as `reference_tick_derived`: zero on a
run whose window opens at Geant4 t=0, the pre-window on a run with one.

The calibration residual
still tests the *geometry* — pitch, velocity, drift direction, all
measurements — but deliberately does **not** test the stated tick: that is a
choice about where t=0 sits, and asking "what if the trigger were 100 ticks
later" must not be reported as a broken detector. How far the choice sits
from the data is reported as `reference_tick_offset_mm` instead.

#### What the readout window hides

The reference tick also decides whether points can leave the detector. On
this batch `num_time_steps = 2701` and one tick is 0.8 mm, so the recordable
ticks 0…2700 span exactly 2160 mm — one full drift — and map precisely onto
`[anode, cathode]`. A nominal x therefore **cannot** fall outside the volume
(measured: 0.04% do, by a few mm at the edges).

Instead the t0 displacement pushes charge off the *end of the window*, where
it is never recorded at all. And that turns out to be almost the whole story
of what "visible" means in this data:

| event / volume | deposits | masked | past the window | of the masked, past the window |
|---|---|---|---|---|
| 0 / 0 | 83,997 | 26.6% | 25.8% | **97.0%** |
| 0 / 1 | 132,430 | 38.2% | 37.6% | **98.1%** |
| 1 / 0 | 173,903 | 86.4% | 86.2% | **99.7%** |
| 1 / 1 | 99,822 | 73.5% | 73.0% | **99.4%** |

So a deposit is invisible here because the readout had closed, not because it
was below threshold. Both point sources lose the same charge for the same
reason, which is what makes them comparable — but it also means this batch
says very little about *threshold* effects. Move the reference tick, or
lengthen the window past one full drift, and the displacement becomes visible
as out-of-volume points instead. Both are counted in the run report and
neither is clipped: a nominal x is an inference, and clipping it would invent
a wall the reconstruction does not have.

#### The energy column — `reader.hit_energy`

`charge` (default) is what the readout measured. The response is bipolar, so
about 16% of hits carry negative charge; that is signal, not error.
`true_de` instead shares each group's true deposited energy over its hits in
proportion to `|charge|` — comparable with a truth cloud's dE, at the cost
of putting a truth quantity into a detected cloud. **`dx` is 0 in both
cases**: a hit is a pixel and a tick, and has no path length, so anything
reading dE/dx sees zero.

#### Geometry — configured, then audited

The pixel geometry is **stated in configuration and checked against the
data**, never measured from it. The order matters: a constant derived from
the same truth it is later compared against cannot fail for a geometry that
is wrong but linear — the fit simply absorbs the error, and a detector
effect this mode exists to measure is calibrated away instead of measured.

| | source |
|---|---|
| anode face | `config/volume_ranges` in the hits file — read for you |
| drift velocity, sampling period | the JAXTPC **sensor** file, via `reader.jaxtpc_sensor_path` |
| pixel pitch, drift direction | `reader.pixel_pitch_mm`, `reader.pixel_drift_direction` — no output file records these |
| reference tick | `reader.hit_reference_tick`; not set: the hits file's pre-window (format 3), else 0 |

The reader applies them as given, converts each group's hit centre, and
measures the distance to the deposits behind it. A disagreement raises,
naming the offending number *and* what the data says it should be:

```
[run] Pixel geometry  (2 volume(s))
  volume 0  [stated]  pitch 4.3200 mm  v 1.6000 mm/us  dt 0.5000 us  drift -1  anode -2160.0 mm  ref tick 0
             data says  pitch 4.3200 mm  v 1.5999 mm/us  dt 0.5000 us  drift -1
             residual   x 0.33   y 1.07   z 1.06 mm   over 14,165 groups
```

Run hit mode without the constants once and the error lists what the data is
consistent with, so the config can be written from it and verified on the
next run. `reader.pixel_geometry_from_fit=true` measures them instead — off
by default and deliberately awkward, because it makes the check circular.

The reference tick is the one constant **not** audited: it is a choice about
where t=0 sits, not a measurement, so asking "what if the trigger were 100
ticks later" must not be reported as a broken detector. Its distance from
the data is reported as `reference_tick_offset_mm` instead.

`reader.pixel_geometry_report` returns all of this per volume after the
first read.

#### `min_pc_size` is a voxel count, and needs re-deriving per readout

`min_pc_size` decides whether a particle is a low-energy scatter. It counts
**occupied voxels**, not rows — row count is a property of the input
sampling rather than of the particle, and Geant4 deposits arrive every
0.3 mm where pixel sensor hits arrive on a 4.32 mm grid. The same particle
is 1 row in one and 40 in the other, so a threshold in rows silently
re-tunes itself when `point_source` changes.

The value follows from a physical rule: a chunk of ionisation is worth
calling a trajectory only when its direction can be read off it, which needs
it to be longer than it is wide. So the threshold is the cell count of a
blob one track-width across, `(width / voxel_size)³`.

| input | track width | implied threshold |
|---|---|---|
| truth deposits | 4.9 mm | (4.9/3)³ ≈ **5** — the default |
| pixel sensor hits (sensor-masked) | 11.9 mm | (11.9/3)³ ≈ **63** — fitted, set by `reader=jaxtpc_pixel` |

A track is about 2.4× thicker in the pixel image, which is diffusion plus the
field response over a few pixel pitches. The pixel value was fitted rather
than derived — each EDepSim particle's LE-ness from its hits against the same
particle's from truth deposits at 5 — and at 63 the two agree on **99.26%**
of particles, not merely the same fraction but the same ones (per-event best
58–70; see [Which pixels: the sensor image](#which-pixels-the-sensor-image)).
An earlier fit, on unmasked hits decoded with the uint8 `group_sizes` bug,
gave 85; it no longer applies.

Note this also changed truth-deposit labelling, from 85.8% to 95.3% LE,
because particles spread over a handful of rows inside one or two voxels are
now correctly measured as non-directional.

#### Two things that change in hit mode

**`distance_threshold` must clear the pixel diagonal.** At a 4.32 mm pitch,
a threshold of 5.2 mm is barely one pixel, so a single missing pixel severs a
track and defragmentation ends up measuring the grid rather than the physics.
Event 0, one event:

| `distance_threshold` | deposits: particles w/ points → partitions | hits: particles w/ points → partitions |
|---|---|---|
| 5.2 mm | 6,900 → 2,519 | 13,308 → 7,181 |
| 6.2 mm (> diagonal 6.11) | 6,900 → 2,495 | 8,845 → 3,924 |
| 8.0 mm | 6,900 → 2,426 | 8,128 → 3,197 |
| 10.0 mm | 6,900 → 2,349 | 7,372 → 2,555 |

The truth deposits never split at all — 0.3 mm deposit spacing keeps a track
connected at any of these thresholds.

**A group can straddle a fragment split.** The `groups/` table rests on the
invariant that it cannot, which holds for deposits (0 of 354,959) and does
*not* strictly hold for hits: the readout leaves gaps the deposit cloud does
not have, and defragmentation can cut there. On the sensor-masked hits it is
rare — 70 of about 574k groups (0.01%) over 10 events; before the mask and
the `group_sizes` fix it was 1.84% — but not zero, so
`check_group_ownership=false` is set for hit mode, and the run resolves each
straddled group by majority and reports how many there were. `hit_labels/` is
unaffected: pixel hits are labelled one by one, not through their group.

#### Delta rays the track hides — `delta_min_standoff`

A low-energy delta ray seen through a diffused readout often cannot be told
from the muon it came off: its hits lie on the track or hug it. With
`delta_min_standoff` set to a distance in mm, a delta ray that never gets
that far from its track is merged into it. *Never gets that far* means that
none of the delta ray's voxels (`particle.voxelize.voxel_size`) is
`delta_min_standoff` or more from the nearest voxel of the track's fragment.
Only the *points* move, into the track's fragment and so into its instance.
The delta-ray particle stays `kDelta`, never LE, and keeps its row,
kinematics and its own `pc_start`/`pc_end`, which lie inside the track's
fragment range. It heads no group, so its `frag_id`/`inst_id` are −1, and its
steps do not count toward the track instance's `first_*`/`last_*`. It applies
to non-primary delta rays heading their own fragment, whose parent is in a
track-like fragment and whose fragment holds nothing else but LE and its own
pieces. It is measured on the clouds step 1 groups, so in hit mode on the
voxelized hits: what the readout can show. 0, the default, disables it;
`reader=jaxtpc_pixel` sets 8 mm. Wire and edepsim leave it off, and their delta
rays are decided as before, by `min_pc_size` and `AbsorbLEScatter`.

It is distance and not a count of voxels off the track because a delta ray
that runs along the track can have many voxels beside it and still be
invisible, while a short one that leaves the track is plain to see. In a hand
scan of event 0 (`sdf_data_03`, pixel, 3 mm voxels), how far a delta ray gets
from its muon matched the call for all 11. The voxels it has off the track
did not: 507 has 19 such voxels, 519 has 21.

| delta ray | voxels off the track | farthest voxel from it | hand scan |
|---|---|---|---|
| 482, 511, 447, 525, 519 | 0, 4, 6, 12, 21 | 0–6.0 mm | hidden |
| 468, 481 | 13, 19 | 6.7, 7.3 mm | hidden (468 marginal) |
| 507, 479, 461, 480 | 19, 54, 69, 145 | 9.0–20.3 mm | visible |

So, at a 4.32 mm pitch, about two pixels: 8 mm merges all those called
hidden, 25–30 delta rays an event. It is for hits only. On the truth deposits
the same delta rays are resolved: 519 gets 12.4 mm from the muon, 481 and
525 9.0 mm, so a deposit-mode cut would merge what the image shows.

### Hit provenance (JAXTPC mode)

Which readout hits belong to which reconstructed object. For a label per hit,
read `hit_labels/` (see [What the output stores](#what-the-output-stores-jaxtpc-input)):
it is aligned with the hits file and needs no join. `groups/` is the
group-level view behind it, kept because it is small and answers questions
about groups directly.

**A `groups/` row is one JAXTPC *group*:** a small cluster of true deposits
in one volume (about four), the unit JAXTPC projects onto the readout and
`group_to_track` assigns a Geant4 track. It is neither a point nor a hit:
points are 3 mm voxels of the deposits (a group's deposits land in 2–4
voxels 38% of the time, a voxel can hold several groups), and each group
leaves many hits, or none. So the three counts are unrelated — 1.04M
groups, 0.59M points and 98.6M hits in 20 events of
`supera_pixel_j004540-004544`. `groups/` records, per group, the fragment
that owns it and one bit saying whether it is low-energy (its fragment is a
`kLEScatter` fragment).

| array | one row is | indexed by |
|---|---|---|
| `points/flat` | a voxel (or deposit) of one particle | the particle ranges `pc_*`, `frag_pc_*`, `inst_pc_*` |
| `groups/fragment_id`, `is_le` | a JAXTPC group | event-global group number: volume `V`'s local group `g` (an index of `volume_V/group_to_track`, a value of `deposit_to_group`) is `volume_offsets[V] + g` |
| `hit_labels/volume{V}/plane{P}/*` | a hit | the hit's CSR entry on that plane in the hits file |

The hits file stores a plane's hits group by group: `group_ids` and
`group_sizes` have one entry per *group record*, and record *r* owns the
next `group_sizes[r]` hits. So a hit's group is a `np.repeat`, not
`group_ids` indexed by hit:

```python
import h5py, hdf5plugin, numpy as np
from pysupera.io_v3 import read_events_v3

with read_events_v3("out.h5") as store:
    frag_owner, is_le, vol_offsets = store.group_owners(ev)
    src   = store.event_sources()              # where event ev came from
    hits_path = src["inputs"]["jaxtpc_hits"][src["input"][ev]]
    entry = int(src["jaxtpc_entry"][ev])

with h5py.File(hits_path) as hits_file:
    plane = hits_file[f"entry_{entry:06d}/volume_0/Pixel"]   # or U / V / Y for wire
    gid   = np.repeat(plane["group_ids"][:], plane["group_sizes"][:]) + vol_offsets[0]
    # gid[k] is hit k's group: gid lines up with hit_labels/volume0/plane0

groups = np.flatnonzero(frag_owner == my_fragment_id)
hits   = np.flatnonzero(np.isin(gid, groups))          # hit (CSR entry) indices
# pixel: this includes the groups' hits off the sensor image, which hit_labels
# labels -1; to match it, keep hits[on[hits]] with
# on = store.hit_labels(ev)[(0, 0)]["on_sensor"]
```

The join is the same either way — a hit names its group, and `groups/` names
the group's owner — so only the plane name changes between readouts. See
[Wire and pixel readout](#wire-and-pixel-readout).

`frag_owner` is the owning fragment's id — its row in the event (in files
before 4.2, its id: read through a `{id: row}` map) — and **`-1` where no
fragment claims the group: a group that left no hit on the sensor image**.
That is common, 23% of groups in that file: 237,768 of 1,035,523 groups in
20 events left no hit at all (most of that charge arrived after the readout
window closed), and 9,196 left hits only off the sensor image; every group
with a hit on the sensor has an owner. Their deposits are not in
`points/flat` either.

`groups/` and `hit_labels/` agree hit by hit on the sensor — a hit's label is
its group's owner for 85,382,533 of 85,382,797 hits (for one fragment of
event 3, the example above with the sensor mask gives exactly its 131,957
labelled hits, and 11,864 more off the sensor without it); the other 264 are hits
of the few groups that straddle a fragment split (see below), which
`groups/` gives to the majority and `hit_labels/` labels one by one. For a
label per hit, use `hit_labels/`.

**No array maps points to groups or hits.** They join through the fragment:
a fragment's points are rows `frag_pc_start : frag_pc_end`, its groups those
with `frag_owner` equal to it, its hits those labelled with it. For the
deposit level, the opt-in voxel map (`store_mapping`) gives each deposit's
voxel, and the hits file's `deposit_to_group` its group.

`pysupera.provenance` has `hits_of_groups` (given the per-hit `gid` above)
and `groups_of_particles` for the same joins.

For instances, derive rather than read — `instance_of_groups(view,
frag_owner)` returns the owning instance per group, and the interaction
follows from the instance's `interaction_id`:

```python
from pysupera.provenance import instance_of_groups
inst_owner = instance_of_groups(store[ev], frag_owner)
```

#### What is stored, and what is not

| | stored? | why |
|---|---|---|
| fragment | yes | the only usable key — see below |
| instance | **no** | a fragment's points lie inside exactly one instance's block, so it follows by containment (verified exact on 29,201 groups) |
| interaction | **no** | follows from the instance's `interaction_id` |
| LE flag | yes | irreducible — see below |

**Why the fragment and not the particle.** The particle is the natural key and
does not work: a group's owner is usually an ordinary member particle, and
only about a sixth of particles get a row — 6,605 of 6,777 owners were
unresolvable in one event. Every fragment *with points* is stored by
construction (0 missing of 29,201), so the fragment is the finest key that
always resolves.

Note that `inst_id` and `frag_id` are **self-markers**, not membership: each
equals `id` on a representative row and is `-1` everywhere else. Membership is
positional, via the point ranges, which is why deriving the instance is a
containment search rather than a column join.

**Why the LE flag cannot be derived.** LE-ness is an attribute of the pysupera
particle, and a fragment mixes LE and non-LE members by design — that is what
its two point ranges are for. Measured, 26–30% of fragments contain both LE
and non-LE groups, so the fragment cannot answer it. Deriving it would mean
knowing which *point rows* a group produced, which is the opt-in deposit map
below. The bit costs 0.17 bytes/group; making it derivable instead, by storing
the owning particles as rows, costs about 20× more.

#### Why groups and not voxels

`group_to_track` gives each group one Geant4 track, but defragmentation splits
a track across several pysupera particles, so `track → particle` is
one-to-many and cannot regroup hits. What rescues it is that a group never
straddles a split — a group is a tight spatial cluster and defragmentation
clusters at `distance_threshold`. Over eight events, none of 354,959 groups
spanned two particles. So `group → particle` *is* a function, and
`hit → group → particle → fragment` is a chain of functions.

Going via voxels would be worse as well as larger: a group's deposits land in
2–4 different voxels 38% of the time, so `hit ↔ voxel` is many-to-many and
would need charge apportionment (`qs_fractions` in the inst file).

The invariant is checked per event, not assumed — `check_group_ownership`
(default true) raises naming the group and the two particles. `groups/` costs
about 21% of the output under LZ4, less under gzip.

#### Seeing it

`vis_hits.html` (wire) and `vis_drift.html` (pixel) show the hit labels
directly — truth voxels beside the readout, hover either side to light up the
other. See
[Browser viewers](#browser-viewers) for its
controls and for preparing its two inputs.

#### Exact per-voxel provenance — `particle.voxelize.store_mapping=true`

Off by default. Writes `<output>_voxmap.h5`, a CSR giving the input deposits
behind every output voxel. This is the exact record the group table
compresses, so it is the thing to enable if `check_group_ownership` ever
fires — and the only way to answer "which deposits made *this* voxel". It is
roughly ten times larger.

### Compression

Output is LZ4 by default (`io.compression`). The browser viewer uses h5wasm,
which supports **gzip only**:

```bash
pysupera-repack out.h5 out_vis.h5 --compression gzip --rechunk
```

`pysupera-repack` also resizes chunks to the final dataset lengths, which is
its other job — see the `repack` block in the config for why that needs a
second pass. Two further options:

```bash
# flip lz4 <-> gzip without having to remember which way round it is
pysupera-repack out.h5 flipped.h5 --compression auto

# compress every chunked dataset, not just those already compressed
pysupera-repack out.h5 small.h5 --compression gzip --scope all
```

`--compression auto` reads the file's dominant filter and swaps lz4 for gzip
or back; it errors rather than guess if the file is uncompressed. `--scope`
defaults to `source`, which leaves an uncompressed dataset uncompressed —
`all` overrides that. On a 100-event file, gzip is 65.4 MiB against LZ4's
89.4 MiB, so gzip is worth it for anything but the fastest reads.

### Inputs and event identity

One output can hold the events of several inputs (see [CLI Usage](#cli-usage)),
so every 4.1 file says, per event, where it came from:

```
inputs/edepsim        (I,) str        the EDepSim inputs, in run order
inputs/jaxtpc_step    (I,) str        their JAXTPC step / hits / sensor files,
inputs/jaxtpc_hits    (I,) str        one row per EDepSim input ("" when not
inputs/jaxtpc_sensor  (I,) str        used; a merged JAXTPC file repeats)
inputs/jaxtpc_step_deposit (I,) str   (format 3)
events/input          (n_events,) int32  row of inputs/ the event came from
events/input_event    (n_events,) int64  its event index in that EDepSim file
events/jaxtpc_entry   (n_events,) int64  its JAXTPC entry (entry_NNNNNN), -1 without
```

When every EDepSim input comes from a dprod production -- it carries
`/dprod/events` -- the event's identity is copied from it unchanged:

```
events/event_id       (n_events,) int64  unique within the origin campaign
events/job_id         (n_events,) int64  the production job that generated it
events/job_event      (n_events,) int64  its number within that job
```

`event_id` is the same in the EDepSim file, the JAXTPC entries (their `event_id`
attribute; sensor/hits/step_deposit in format 3) and here, so it pairs an event
across all of them. It is unique within the campaign whose stage 1 generated the
events (dprod's `@origin_campaign`), not within a derived campaign's own name.
`EventStoreV3.event_ids()` and `.event_sources()` return these columns.

### Issues

Some checks report a problem but let the run go on. Each such check records
what it found under a fixed integer code, in the `issues/` group, because a
warning printed into a production log goes unseen. The group is always
written, so an empty one says the checks ran and found nothing.

```
issues/event           (I,) int64   event index; -1 for the whole file
issues/code            (I,) int32   see the table below
issues/geant4_trackid  (I,) int64   the track concerned; -1 for none
issues/message         (I,) str     what was found
issues/codes/          code, name, description of every code
```

The root attribute `n_issues` holds the total, and `issues.attrs["n_<name>"]`
the count for each code. `EventStoreV3.issues()` returns the group as arrays.
The end of the run log lists the codes found and their first messages.

| code | name | recorded when |
|---|---|---|
| 1 | `PRIMARY_TABLE_MISMATCH` | the primary table and `parent_track_id == -1` disagree about a track (one row per track); the table is used |
| 2 | `NO_PRIMARY_TABLE` | the input has no primary table, so the parent-less particles were taken as primaries (once per file) |
| 3 | `EMPTY_IMAGE` | every particle of an event has an empty point cloud, and `allow_empty_image=true` let the run go on |
| 4 | `OUTSIDE_READOUT_WINDOW` | none of an event's deposits arrived inside the readout window; the event was written empty |

Codes are never renumbered or reused, so counts can be summed across files.

### Expert and debugging output

Off by default, regenerable, and not intended for analysis.

#### The voxel mapping — `particle.voxelize.store_mapping=true`

Writes `<output>_voxmap.h5`: for every output voxel, which input deposits were
merged into it and with what energy. Two nested CSR levels:

```
particles/id, particles/vox_offsets   ->  a particle's voxels; id is its row
                                          in the output (4.2), -1 if it has none
voxels/input_offsets                  ->  a voxel's input points
flat/input_ids, flat/input_energies   ->  original point index + its energy
```

It carries one row per *input* deposit rather than per voxel, so it is
typically larger than the physics output itself. Nothing is computed when it is
off.

#### Seeing every instance — `instance_output=all`

Writes every instance the merger produced, including those that deposited
nothing and that nothing visible descends from. Use it to inspect the merger's
raw output; `traceable` is what analyses should read.

#### Per-merge records — `enable_diagnostics=true`

Records every merge decision in memory. Not written to the output file.


---

## Training Data (PyTorch)

`pysupera.torchdata` turns a 4.x file into batches for panoptic-segmentation
training. Install the extra first:

```bash
pip install -e ".[torch]"
```

```python
from pysupera.torchdata import make_dataloader

loader = make_dataloader("out.h5", batch_size=4, distributed=True,
                         num_workers=4)

for batch in loader:                      # batch_size counts *events*
    for ev in batch["events"]:
        x = ev["points"]                  # (V, 4) float32 — x, y, z, E
        s = ev["voxel_sem"]               # (V,) semantic label
        i = ev["voxel_instance"]          # (V,) instance id
        k = ev["voxel_interaction"]       # (V,) interaction id
```

It reads `points/flat`, so for a JAXTPC file the input is the truth voxels,
not the detector hits. A loader that pairs the JAXTPC hits file with
`hit_labels/` (the intended model input for JAXTPC runs) is not written yet;
`read_events_v3(...).hit_labels(ev)` gives the labels to build one from.

Point clouds differ in length between events, so a batch stays a **list** of
events rather than a padded tensor; `batch_size` therefore means exactly a
number of events. `to_torch(ev, device)` converts one event's arrays to
tensors when the model needs them.

Alongside the three per-voxel label arrays, each event carries the object-level
tables `ev["instances"]` and `ev["interactions"]` — the same columns described
under [Particle columns](#particle-columns) and
[Interaction columns](#interaction-columns), restricted to instance rows. An
interaction's id is its row index, which is what `voxel_interaction` holds.

### Voxel merging

Model input is one row per voxel, but a voxel can receive energy from several
instances. Overlaps are resolved as follows:

- **Energy is summed** over every contribution, so no charge is lost.
- **Labels come from the winning contribution**, chosen by semantic priority
  `kTrack > kShower > kDelta > kMichel > kLEScatter`, then by earliest time
  within a class.

A track crossing a shower therefore keeps the voxel, and among two showers the
earlier one does. On a sample event ~10% of raw points share a cell with
another instance's.

### Low-energy scatters — `include_le`

LE points — those of `kLEScatter` fragments, blobs with no trajectory — are
**excluded by default**:

```python
loader = make_dataloader("out.h5", include_le=True)   # keep them
```

The flag governs the voxel data as a whole — input coordinates, energy, and all
three label arrays — so the model never sees a point that the labels do not
describe, and an excluded point contributes no energy either. Since 4.0.0 a
low-energy deposit absorbed into a track or shower is that track's or
shower's and is kept. Over three sample events the flag removes 22–29% of
the voxels and 6–8% of the energy: the blobs with no trajectory — Compton and
photoelectron blobs, scattered recoils — that touched nothing (3.3.0, which
also counted absorbed deposits and Compton blobs merged into photon
fragments, removed about 30% and 13%).

A point counts as LE when it lies in an instance's LE run — the LE fragments
grouped into it, `[inst_pc_le_start, inst_pc_end)` (see
[Point ordering](#point-ordering-and-why-it-matters)) — and is labelled
`kLEScatter` whatever its host is. Its instance and interaction labels remain
the host's, so it stays attributed to the shower or track it was grouped
with.

`instances` carries every particle column of the instance rows, the
kinematics included (`mass`, and the `(n, 4)` `start_pos` … `end_mom`; see
[Kinematics](#kinematics)).

### Distributed training

`distributed=True` attaches a `DistributedSampler` so each rank sees a disjoint
shard of events. Call `loader.sampler.set_epoch(epoch)` at the top of every
epoch, or each rank replays the same order. Note that
`DistributedDataParallel` itself wraps the *model*; this module covers the
input side.

The HDF5 handle is opened lazily per worker, so `num_workers > 0` is safe.


### Profiling and W&B logging

`StreamMonitor` times the pipeline and samples memory around a loader:

```python
import wandb
from pysupera.torchdata import make_dataloader, StreamMonitor

wandb.init(project="lartpc-panoptic")

loader = make_dataloader("out.h5", batch_size=4, num_workers=4,
                         distributed=True)
mon = StreamMonitor(device="cuda", prefix="data")

for epoch in range(n_epochs):
    for batch in mon.iterate(loader, epoch=epoch):
        train_step(batch)               # already staged on the GPU

print(mon.finish())                     # also writes the W&B run summary
```

`iterate` stages each batch to *device*, forwards *epoch* to the
`DistributedSampler`, and logs per step. The metrics come in two kinds, and
mixing them up is the easy mistake.

**Main-process wall time.** These partition one iteration and sum to `step_s`:

| Metric | Meaning |
|---|---|
| `wait_s` | how long the loop **blocked** in `next(loader)` — workers not yet done, plus shipping the finished batch back and rebuilding it here |
| `stage_s` | host-to-device transfer |
| `consume_s` | the loop body — your training step, measured across the `yield` |
| `step_s` | `wait_s + stage_s + consume_s`, i.e. the real per-iteration wall time |
| `stall_fraction` | `wait_s / step_s` — **the headline number** |

**Worker-side cost.** Summed over the batch's events, measured wherever they
were produced:

| Metric | Meaning |
|---|---|
| `read_s` | h5py decompress + slice |
| `preprocess_s` | `build_event` (voxel merge, labels) plus any `transform` |
| `collate_s` | assembling the batch |
| `payload_mb` | array bytes the batch ships to the parent |
| `payload_mb_per_s` | `payload_mb / wait_s` — the rate batches actually arrive |

With `num_workers > 0` these run in other processes, concurrently with the
training step and with each other, so **their sum routinely exceeds `step_s`**.
They say what the work costs, not what it delays. Only `stall_fraction`
answers "is input the bottleneck".

Throughput and memory are logged alongside: `events_per_s`, `points_per_s`,
`n_points`, `batch_size`, and `cpu_rss_mb`, `cpu_rss_total_mb`,
`cpu_available_mb`, `gpu_alloc_mb`, `gpu_reserved_mb`, `gpu_peak_mb`,
`gpu_free_mb`, `gpu_total_mb`.

**`cpu_rss_total_mb` includes the worker processes**, which is where reading
and pre-processing actually allocate; the parent's own `cpu_rss_mb` says
nothing about them. On a 100-event file each worker added ~210 MiB over the
parent's 630 MiB, so eight workers cost ~4 GiB of host memory. Workers share
copy-on-write pages with the parent, so the total is an upper bound.

Enumerating children scans `/proc` and costs ~4.6 ms against ~0.2 ms for the
rest of the snapshot, so the handles are cached and re-enumerated only when
one dies or `profiling.CHILDREN_REFRESH_S` elapses — except that an *empty*
cache expires after `EMPTY_REFRESH_S`, since nothing in it could signal that a
worker pool has since appeared.

`summary()` adds totals and means, plus `wall_s` — measured by one clock
spanning the whole loop rather than summed — and `unaccounted_s`, the
difference between the two. That covers whatever falls outside a step — the
monitor's own overhead, and gaps between epochs such as tearing a worker pool
down — and should stay near zero; if it does not, something outside the
measured path is eating the clock. `first_wait_s` and `max_wait_s` isolate worker start-up, which
normally dominates every other wait.

Reading the output — two events per epoch, five epochs, a toy MLP, with one
warm-up epoch discarded:

```
                                   num_workers=0   nw=4,persist   nw=4,respawn
  wall                                   0.171 s        0.197 s        1.501 s
  wait_s      (blocked)        per step  13.87 ms       14.63 ms     120.18 ms
  stage_s     (host->device)   per step   0.41 ms        0.64 ms       1.13 ms
  consume_s   (training step)  per step   2.38 ms        3.41 ms       5.68 ms
  read_s      (worker)         per step   4.22 ms        9.46 ms      21.63 ms
  preprocess_s(worker)         per step   9.52 ms       12.86 ms      13.14 ms
  stall_fraction                           0.833          0.783          0.946
  first_wait_s                            9.8 ms        28.6 ms       230.1 ms
```

Three things worth reading off it:

- **`stall_fraction` is ~0.8 everywhere**, because the toy model is far too
  small to hide the input pipeline. That is the number to watch: with a real
  model `consume_s` grows and the fraction falls.
- **Workers do not help at this scale.** Two events per epoch is not enough
  work to amortise shipping batches between processes, so `num_workers=4` is
  marginally *slower* than loading in-process.
- **`persistent_workers=True` matters far more than the worker count.**
  Without it the pool is torn down and respawned every epoch, `first_wait_s`
  goes from 29 ms to 230 ms, and wall time is 8.8× worse. Pass it through
  `make_dataloader` to the DataLoader.

Beware one trap when reading your own numbers: the first steps of a process
pay for CUDA, cuBLAS and autograd initialisation, and that lands in
`consume_s`. Before the warm-up epoch above was added, `consume_s` read
116 ms against a true 2.4 ms. **Discard the first epoch when benchmarking.**

`StreamMonitor` warms the CUDA transfer path on construction, because the
first host-to-device copy in a process otherwise pays ~35 ms of lazy
initialisation against the ~1 ms a warm copy costs. Some first-step cost
remains while the caching allocator grows, so **discard step 1 when
benchmarking**.

The pieces are usable on their own: `pysupera.profiling.memory_snapshot()`
returns the memory dict, `WandbLogger` is the rank-aware no-op-safe sink, and
`stage_batch(batch, device)` returns `(batch, seconds)`.

Overhead is small enough to leave on: the per-event timing is two
`perf_counter` calls, and a memory snapshot is ~0.2 ms. Both can be turned off
anyway — `profile=False` on `make_dataloader`, `memory=False` on the monitor —
and `unaccounted_s` tells you whether it is worth it.


---

## CLI Usage

After installation the `run_pysupera` command is available:

```bash
# Basic run
run_pysupera io.input_path=/data/in.h5 io.output_path=/data/out.h5

# Use CPU multi-threaded backend, 8 threads
run_pysupera checker=cpu_multi checker.n_jobs=8

# Adjust distance threshold, disable verbose output
run_pysupera distance_threshold=3.0 verbose=false

# Enable defragmentation preprocessing
run_pysupera particle.defragment=true particle.min_pc_size=5

# Hydra parameter sweep (multiple runs)
run_pysupera --multirun \
    checker=gpu,bulk_gpu \
    distance_threshold=3.0,5.0,7.0
```

The working directory is not changed by Hydra, so relative paths in `io.*` resolve against the directory where the command is invoked.

**Several inputs, one output.** `io.input_path` may be a list. Each
`reader.jaxtpc_*_path` is then either a list of the same length (one JAXTPC
file per input) or one path all inputs share -- the files JAXTPC writes with
`--merge-output`, which hold the events of every input; pysupera finds each
EDepSim event's JAXTPC entry by its identity attributes:

```bash
run_pysupera reader=jaxtpc_wire io.layout=label io.output_path=/data/supera_wire_j000120-000121.h5 \
    "io.input_path=['/data/edepsim_j000120-000120_mctruth.h5','/data/edepsim_j000121-000121_mctruth.h5']" \
    "reader.jaxtpc_seg_path=['/data/edepsim_j000120-000120_step.h5','/data/edepsim_j000121-000121_step.h5']" \
    reader.jaxtpc_inst_path=/data/hits/sim_wire_hits_jaxtpc_wire_j000120-000121.h5 \
    reader.jaxtpc_step_deposit_path=/data/step_deposit/sim_wire_step_deposit_jaxtpc_wire_j000120-000121.h5
```

(Format 3, as dprod's stage 3 runs it: the step files are per input, like the
mctruth files.)

The events are written in input order; `events/input` says which input each
came from (see [Inputs and event identity](#inputs-and-event-identity)).

---

## Compute Backends

Select the backend via the `backend` parameter of `ParticlePartitioner` or `checker=<name>` in the Hydra config.

| Backend name | Config key | Requirement | Description |
|---|---|---|---|
| `cpu-single` | `cpu_single` | `scipy` | Single-threaded KDTree; **default** |
| `cpu-multi` | `cpu_multi` | `scipy`, `joblib` | KDTree + joblib thread pool |
| `gpu` | `gpu` | `cuml` (RAPIDS) | RAPIDS NearestNeighbors (brute-force L2) |
| `bulk-gpu` | `bulk_gpu` | `cupy` | CuPy chunked brute-force; accepts `chunk_size` |
| `numba` | `numba` | `numba`, CUDA | CUDA kernel with shared-memory tiling; accepts `block_size` |
| `cell-hash-cpu-single` | `cell_hash_cpu_single` | `scipy` | Cell-hash spatial index, single thread |
| `cell-hash-cpu-multi` | `cell_hash_cpu_multi` | `scipy`, `joblib` | Cell-hash + joblib |
| `cell-hash-gpu` | `cell_hash_gpu` | `cupy` | Cell-hash on CPU, distance kernels on GPU |

For the partition-level proximity mode (the hot path), all CPU backends override `batch_check_cloud_proximity` to build the parent KDTree **once** per candidate group rather than once per pair.  That mode never uses per-particle trees, so `cpu_single` builds a particle's KDTree, bounding box and centroid only when the particle-level path first asks for it.

On LArTPC events the default is also the fastest CPU choice. `partition_combined`
over the same 3 pixel events (16 cores):

| `checker=` | `partition_combined` |
|---|---|
| `cpu_single` | **3.4 s** |
| `cpu_multi` | 7.8 s |
| `cell_hash_cpu_multi` | 16.9 s |
| `numba` | 24.9 s (includes JIT compilation) |

Most candidate groups are small, so thread dispatch costs more than it saves.

### Pipeline performance

`run_pysupera` prints a time profile per stage at the end of a run
(`report=true`). On the sample batches (10 events each, `checker=cpu_single`,
one process), wall time including start-up and I/O:

| run mode | wall | per event | largest stages (s per event) |
|---|---|---|---|
| EDepSim only | 19.7 s | ~2.0 s | partition 0.73, defragment 0.15, voxelize 0.13, write 0.11 |
| JAXTPC wire | 29.0 s | ~2.9 s | write 0.93, partition 0.70, defragment 0.16, voxelize 0.16 |
| JAXTPC pixel | 49.6 s | ~5.0 s | partition 1.66, write 0.82, voxelize 0.60, defragment 0.40 |

A pixel event is the heaviest: about 2.9M hits are read, 2.5M of them (the
on-sensor ones) partitioned, and all 2.9M labelled. Reading the hits and
sensor files takes about 0.8 s per event, outside the stage profile. For wire,
writing (`hit_labels/` for 1.7M hits per event, compressed) is the largest
stage. The run is single-process; throughput scales by
running files, or event ranges, as separate processes.

Two changes (September 2026) cut the pixel time by 27% with output
bit-for-bit identical — checked dataset by dataset on 10 events of each mode:

| stage (10 events, mean of 3 alternating runs) | before | after | |
|---|---|---|---|
| pixel voxelize | 21.6 s | 6.0 s | 3.6× |
| pixel defragment | 10.1 s | 4.0 s | 2.5× |
| pixel wall | 68.3 s | 49.6 s | −27% |
| wire voxelize / defragment | 2.5 / 2.5 s | 1.6 / 1.6 s | ~1.6× |
| wire wall | 35.5 s | 29.0 s | −18% |
| EDepSim voxelize / defragment | 2.3 / 2.7 s | 1.3 / 1.5 s | ~1.8× |
| EDepSim wall | 22.8 s | 19.7 s | −13% (noisy) |

Before them, a profile of 3 pixel events put 83% of the stage time in three
places: one `np.unique(keys, axis=0)` in the voxelizer (1.4 s per event),
14,212 per-particle KD-tree and connected-components calls in
defragmentation (1.35 s per event, mostly set-up overhead on tiny clouds),
and partitioning. The first two are described under
[Voxelization](#voxelization-1) and [Defragmentation](#defragmentation-1).
Repeated runs of identical code on this machine varied by up to 35%, so
compare stage times across alternating runs rather than single wall times.

Three more changes (October 2026) take another 16–26% off, with output
bit-for-bit identical. Every dataset and attribute matched over all 100 events
of `sdf_data_03` (pixel, EDepSim only) and `sdf_data_03_wire`:

- the true deposits behind the hits are voxelized in one pass for all
  particles instead of once per particle (see [Voxelization](#voxelization-1));
- `cpu_single` builds per-particle KD-trees only on demand, since
  partition-level proximity never uses them (see [Compute Backends](#compute-backends));
- `AbsorbLEScatter` finds touching pairs with one `sparse_distance_matrix`
  and NumPy instead of `query_ball_tree` and a Python loop. (It kept the
  candidate order, which then still decided merges; since November 2026
  nothing does, see [`AbsorbLEScatter`](#absorblescatter).)

Timings are for 20 events, mean of 2 alternating serial runs. The two runs
agreed within 2%.

| | before | after | |
|---|---|---|---|
| pixel wall | 131.7 s | 109.7 s | −17% |
| pixel `write_event` (truth voxels) / `partition_combined` / `partitioner_init` | 23.9 / 44.9 / 5.1 s | 13.6 / 38.0 / 0.5 s | |
| wire wall | 80.5 s | 59.4 s | −26% |
| wire `write_event` / `partitioner_init` | 29.9 / 5.0 s | 14.0 / 0.5 s | |
| EDepSim wall | 69.8 s | 58.4 s | −16% |
| EDepSim `partition_combined` / `partitioner_init` | 30.3 / 9.2 s | 28.2 / 0.7 s | |

In wire, `partition_combined` rose from 17.4 s to 18.4 s, consistently but
unexplained. On the same calls the new `AbsorbLEScatter` search is faster in
every mode: 1.64 s against 1.86 s for wire over 10 events.

---

## Algorithms

### Voxelization

`VoxelizeProcessor` voxelizes every particle of an event in one pass. Each
point gets the key (particle index, vx, vy, vz), and one `np.unique` over the
keys gives the output voxels and, per point, the voxel it went into; the
merge rules are then applied per column with `ufunc.at`.

The row-wise `np.unique(keys, axis=0)` sorts a structured view and is an
order of magnitude slower than a 1-D sort, so `_unique_rows` packs the four
columns into one int64 instead — each offset to start at zero, most
significant first, which sorts in the same lexicographic order — and unpacks
the unique keys afterwards. It falls back to the row-wise call if the column
ranges need more than 63 bits. On 3.3M rows: 0.14 s instead of 2.46 s, same
result.

For JAXTPC input the stored truth voxels are made separately
(`provenance.voxelize_truth`), because they carry columns the generic merge
rules do not know: theta, phi and p come from the earliest step in the cell.
They are made for all particles in one pass (`provenance.voxelize_truth_many`),
which uses the same packed-key sort on (particle, cell); per particle it gives,
bit for bit, what `voxelize_truth` gives for that particle alone.

### Defragmentation

The defragmenter screens every particle first (one point, two touching
points, or a bounding box within eps: one cluster, nothing to do) and
clusters the rest. The `scipy` backend clusters them all together
(`ScipyDefragmenter._get_labels_many`): the clouds are stacked with a fourth
coordinate `k · (⌈eps⌉ + 1)` for cloud *k*, so points of different clouds are
always more than eps apart, while within a cloud the fourth term is exactly
zero and distances are unchanged. One KD-tree `query_pairs` and one
`connected_components` then replace one of each per particle — 14k per pixel
event.

`connected_components` numbers components in order of their lowest node, so
a cloud's components form a contiguous run of labels starting at its first
point's label; subtracting that gives exactly the labels a per-cloud call
returns. The labels themselves matter, not just the partition:
`_split_fragments` numbers the spawned LE particles in label order. The
`gpu` and `rapids` backends, and `n_jobs ≠ 1`, keep the per-particle path.

### Partition-level Incremental Algorithm

The main algorithm (`_build_partitions_incremental`) maintains one representative `Particle` per partition.  A representative carries:
- All scalar attributes (PDG, semantic type, ancestry) of the particle that "won" each merge.
- A **lazily concatenated** point cloud (`_cloud_parts`) that is the union of all constituent particles' point clouds—concatenation is deferred until a proximity query actually needs the full array.

**Initialisation:**
- A `UnionFind` structure over all *n* particles.
- One representative per particle (shallow copy, `_cloud_parts = [original_cloud]`).
- `rep_lookup`: `particle_id → representative Particle`.
- `rep_members`: `id(rep) → [list of particle IDs]` (reverse map for O(|partition|) updates).

**Pass loop** (repeats until convergence, ≤ `max_passes`):

For each condition:

1. **Unconditional merges** (`get_unconditional_merges`): topology-driven pairs requiring no proximity check (e.g. photon → e⁺e⁻ from `PhotonDecay`).
2. **Candidate generation** (`get_rep_candidates`): directed `(child_rep_id, parent_rep_id)` pairs among current partition representatives.  Pairs are resolved to UF roots, deduplicated, then grouped by parent representative.
3. **Batch proximity check** (`batch_check_cloud_proximity`): for each parent group, the parent's cloud is materialized once (lazy concat), a single KDTree is built, and all children in the group are queried against it.
4. **Post-filter** (`post_filter`): condition-specific constraint (e.g. one merge per `kLEScatter`).
5. **Merge**: for each accepted pair, the child partition is absorbed into the parent.  The parent's `_cloud_parts` list is extended with the child's chunks (no allocation).  `rep_members` allows O(|child partition|) update of `rep_lookup`.

The loop terminates when a full pass over all conditions produces zero new merges.  At the end, surviving reps materialize their deferred clouds with a single `np.concatenate`.

**Complexity (per pass):**  
- Candidate building: O(n_reps) per condition.  
- Proximity checks: O(n_candidates × n_points_per_cloud / n_unique_parents) KDTree queries; each parent tree is built once.  
- `rep_lookup` update: O(|merged partition|) per merge (instead of O(n) with a full scan).

---

### Proximity Check

Two point clouds are considered *touching* if the minimum Euclidean distance between any point in one cloud and any point in the other is ≤ *D*.

The default implementation:
1. **Bounding-box rejection**: if the minimum possible distance between the two bounding boxes exceeds *D*, return `False` immediately (no KDTree needed).
2. **KDTree query**: build a `scipy.KDTree` on cloud B, query all points of cloud A with `distance_upper_bound = D`, return `True` if any distance ≤ *D*.

GPU backends (`GPUChecker`, `BulkGPUChecker`) override this with device-resident implementations and do not construct a CPU KDTree.

---

### Condition Pipeline

Each condition uses a three-stage pipeline:

```
get_candidates / get_rep_candidates
        ↓  (candidate pairs, O(n_class_A × n_class_B) in the worst case)
batch_check_proximity / batch_check_cloud_proximity
        ↓  (touching pairs only)
post_filter
        ↓  (merge pairs)
```

Only the touching subset proceeds to `post_filter`, and only the final `merge_pairs` are applied to the Union-Find structure.

---

## Conditions Reference

### `PhotonDecay`

**Purpose:** Merge the e⁺e⁻ pair a photon (PDG 22) converted into (`kConversion`) into the photon's partition, and pieces defragmentation cut off the photon itself.  A photon's Compton electrons and photoelectron are left alone: a shower starts at the pair production, and whether they belong to a shower *instance* is decided by genealogy in `merge_em_showers` (only when their photon is itself inside a shower).  The photon is promoted from `kLEScatter` to `kShower` only when it converts.

**Mechanism:** Purely topology-based (`get_unconditional_merges`).  A photon has no deposits of its own at the conversion; its spatial extent from there on is its pair's.  No proximity check is performed.

**Merge direction:** child (e⁺/e⁻) → parent (photon).  The photon representative survives and its `point_cloud` grows to include all child points.

**When to run:** Always first, before any proximity-based condition, so that the photon's cloud is populated before it participates in further proximity checks.

---

### `TouchingEMShower`

**Purpose:** Merge PDG-11/22 parent–child pairs that share a common ancestor and whose point clouds are spatially touching.

**Candidate filter:**
- Both particles have PDG code 11 or 22.
- Direct parent–child relationship.
- Same `ancestor_id`.

**Merge direction:** child → parent (directed by the parent–child tree).

**When to run:** After `PhotonDecay`, to consolidate EM shower fragments.

---

### `CombineLEScatters`

**Purpose:** Consolidate transitively connected `kLEScatter` particles into a single `kLEScatter` representative before absorption.

**Motivation:** `AbsorbLEScatter` makes pairwise decisions.  Without pre-consolidation, a chain *Shower A – LEScatter B – LEScatter C* may not correctly absorb B and C into A if A and C are not directly touching.

**Candidate filter:** All pairs of distinct `kLEScatter` partition representatives.

**Representative:** The pieces that touch, directly or through others, become
one partition, and its representative is chosen once for the whole group: the
member created earliest (Geant4 start time), then the smaller id.

The representative's genealogy is the group's: `AbsorbLEScatter` ranks
partners by it, and the instance building walks its parents. An ancestor is
created before its descendants, so of a photon and its photoelectron the
photon represents the group, and the group follows the photon into its
shower. A photoelectron there would stop the walk, since a photon's
secondaries join a shower only through their photon.

Until November 2026 the direction was decided pair by pair, the piece with
more points becoming the parent, and the pairs were applied one after another,
so their order could decide the representative: in a chain A–B–C with B the
smallest, whichever of A and C came second represented all three. The energy
tie-break it documented never applied, because a representative's cloud holds
only x, y, z. Most EDepSim LE pieces are one point, so sizes tied and the
piece listed first won, which was mostly the ancestor, by accident. Choosing
the largest piece instead took 70% of the EDepSim LE points out of their
showers, which is what showed that the genealogy, not the size, has to decide.

**When to run:** Before `AbsorbLEScatter`.

---

### `AbsorbLEScatter`

**Purpose:** Absorb each `kLEScatter` partition into at most one touching non-`kLEScatter` neighbour.

**Candidate filter:** All pairs between `kLEScatter` representatives and non-`kLEScatter` representatives.

**Post-filter:** One merge per `kLEScatter`. When an LE partition touches several non-LE partitions, it goes to the first of these that leaves one:

1. **Nearest ancestor** — the partition holding its parent, else its grandparent, and so on up the chain. A low-energy piece goes where it came from: a delta ray to its track, not to a shower crossing it.
2. **Nearest relative** — the partition holding the particle it shares the nearest common ancestor with: fewest steps up, then fewest down (a sibling's shower before a cousin's). Ancestors come first, so a piece never goes to its own descendant over its parent.
3. **Its own interaction** — a partition of the same interaction. Merging across interactions is allowed, but only when nothing of its own touches.
4. **Most contact** — the most LE points within D of the partner.
5. **Closest point.**
6. **Earliest creation** — the Geant4 start time of the partner's representative.
7. **Smallest id** — only for an exact time tie: particles made in one Geant4 step, or primaries of one vertex.

The genealogy is that of the LE partition's representative (see [`CombineLEScatters`](#combinelescatters)). Every key is a property of the event, so the result does not depend on the order particles or candidates are listed in. Until November 2026 a piece whose parent's partition did not touch took the first pair of a set of list positions: any change elsewhere in the event, even a particle with no points changing type, reordered it. On 20 pixel events that was 38% of the LE pieces touching more than one partition, and 19% with EDepSim deposits; 87–88% of those had a grandparent or a more distant ancestor among the partners.

**Merge direction:** `kLEScatter` representative → non-`kLEScatter` representative.

**When to run:** Last, after `CombineLEScatters`.

---

## Diagnostics

Enable with `enable_diagnostics=True`:

```python
partitioner = ParticlePartitioner(particles, 5.0, enable_diagnostics=True)
partitions  = partitioner.partition_combined(conditions)

# Why were particles 42 and 99 not merged?
print(partitioner.why_not_merged(42, 99))

# All recorded decisions involving particle 42
partitioner.print_all_decisions_for_particle(42)

# Aggregate summary
partitioner.print_diagnostics_summary()

# Export to JSON
partitioner.export_diagnostics("decisions.json")
```

Diagnostics add a per-pair record overhead.  With diagnostics disabled (the default), proximity checks use the fast `batch_check_proximity` path with no per-pair Python callback.

---

## Assumptions

1. **Coordinate units** — `distance_threshold` must be in the same units as the x, y, z columns of `point_cloud` (typically millimetres for LArTPC geometry).

2. **Parent–child completeness** — Each `parent_id` referenced by a particle should correspond to another particle in the same event list.  Enable `check_particle_tree: true` to validate this at runtime.  `children_map` and `ancestor_map` are built from the provided list; missing parents silently produce empty child lists.

3. **Single event at a time** — `ParticlePartitioner` is constructed fresh for each event.  The internal KDTree index (`checker`) is built during `__init__` and covers the particles as they exist at construction time.  Particles added by preprocessing (defragmenter splitting) must be passed to the constructor after preprocessing is complete.

4. **`_cloud_parts` attribute** — The incremental algorithm attaches `_cloud_parts` to each representative `Particle` object (a `list[ndarray]` of point-cloud chunks used for deferred concatenation).  This attribute is an internal implementation detail of the partitioner and is not serialised to HDF5.

5. **Point cloud columns** — Columns 0–2 are always treated as x, y, z.  Additional columns (time, energy deposit, dEdx, etc.) are carried through the pipeline unchanged but are not used by any proximity or condition logic.

6. **Order independence** — no condition's result depends on the order particles or candidates are listed in: `AbsorbLEScatter` ranks partners by genealogy, interaction, geometry and creation time, and `CombineLEScatters` chooses each group's representative from the whole group. `tests/test_conditions.py::TestLEOrderIndependence` checks it with shuffled particle lists.

7. **Convergence** — The pass loop terminates when no new merges occur in a complete pass.  The loop is capped at `max_passes=10` as a safety guard.  In practice, 1–2 passes are sufficient for typical LArTPC events.

8. **GPU availability** — GPU backends (`gpu`, `bulk-gpu`, `numba`, `cell-hash-gpu`) raise an `ImportError` at construction time if the required libraries are not installed.  The CPU backends (`cpu-single`, `cpu-multi`, `cell-hash-cpu-single`, `cell-hash-cpu-multi`) require only `scipy` and optionally `joblib`.
