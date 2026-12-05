"""
Layout computation for the 4.0.0 on-disk format.

One ``particles`` table plus one flat point array.  A particle row carries its
own identity and kinematics and, when it represents a group, that group's
columns as well:

    id                   the row's index within its event (4.2): ``id == k``
                         for the event's k-th row, so an id indexes the
                         event's rows directly.
    frag_id / inst_id    the *id of the group's representative*.
                         A representative therefore satisfies ``frag_id == id``,
                         which is how the levels are enumerated.  ``-1`` means
                         the particle heads no group at that level.
    frag_pc_start/end    the fragment's slice of the point array
    inst_pc_start / inst_pc_le_start / inst_pc_end
                         the instance's slice, non-LE points first: non-LE in
                         [start, le_start), LE in [le_start, end)
    *_merge_count        Geant4 particles merged into the group

LE is a property of the *fragment*: a point is LE when the fragment holding
it is a ``kLEScatter`` fragment -- a blob with no trajectory.  A low-energy
scatter absorbed into a non-LE fragment by proximity has become part of a
trajectory and is not LE, whatever its own ``sem_type`` says.  So a fragment
is wholly LE or wholly not, and one range describes it.  This holds because
proximity is the only way stage 1 puts an LE particle into a non-LE
fragment: PhotonDecay takes a photon's conversion pair only, not its Compton
electrons or photoelectron.  LE fragments that join an instance by genealogy
-- the Compton blobs of a photon inside a shower -- stay LE.

Kinematics: ``mass``, ``start_*`` and ``end_*`` are the row's own Geant4
particle's.  ``first_*`` and ``last_*`` describe an *instance* and are on
instance rows only; see :mod:`pysupera.kinematics`.

This module does the part that has to be right before any bytes are written:
deciding which particles to store, what order the points go in, and what those
ranges are.  It is deliberately free of HDF5 so it can be tested directly.

Two invariants it establishes
-----------------------------
*Nesting.*  Points are ordered by ``(interaction, instance, LE, fragment,
particle)``.  Because instances partition into fragments and fragments into
particles, every level's points are then a single contiguous slice, so one
``(start, end)`` pair per level suffices and no per-point group labels are
needed.  That is checked on every event rather than assumed: each range must
hold exactly its members' own rows, or the layout raises
:class:`LayoutError`.  It once failed silently -- an empty fragment of an
unwritten instance, whose members sorted apart, claimed the rows of the
particles between them -- and it would again for a group whose members span
two interactions.

*Ids are rows.*  The partitioner numbers every particle of the event; only
some get a row.  Once the rows are chosen, every id column --
:data:`ID_COLUMNS` -- is rewritten to row indices, so ``parent_id``,
``frag_id`` and the rest index the event's rows directly.  Every id written
names a row; arrays written after the layout (hit_labels, the group table,
the voxmap) go through :meth:`EventLayout.to_rows`, which gives ``-1`` for
a particle with no row.

*Walkable genealogy.*  Only a fraction of Geant4 particles are stored, so a
stored particle's true parent may be absent.  ``parent_id`` is therefore
redirected to the nearest *stored* ancestor.  Every row's Geant4 primary
is stored -- an instance's whole ancestry, any other row's primary alone --
so ``parent_id == id`` marks exactly the Geant4 primaries, and walking
``parent_id`` always terminates on one rather than dangling.
"""

from __future__ import annotations

from collections import namedtuple

import numpy as np

from .utils import SemanticType as _ST

#: Low-energy scatter.  Sorting on this splits each instance into a non-LE
#: block followed by an LE block; see build_layout.
_LE_SEM = _ST.kLEScatter

#: Columns holding particle ids.  build_layout rewrites them to row indices.
ID_COLUMNS = ("id", "parent_id", "ancestor_id", "frag_id", "inst_id",
              "frag_parent_id", "inst_parent_id", "frag_inst_id")

#: Kinematic columns, each (rows, 4) float64.
KINEMATICS_COLUMNS = ("start_pos", "start_mom", "first_pos", "first_mom",
                      "last_pos", "last_mom", "end_pos", "end_mom")

#: The ones joined from the row's Geant4 particle; see
#: :func:`pysupera.readers.format_edepsim_h5.particle_kinematics`.
TRACK_KINEMATICS_COLUMNS = ("start_pos", "start_mom", "end_pos", "end_mom")

#: The ones a group's row takes from its group: an instance row its
#: instance's, any other fragment row its fragment's; see
#: :func:`pysupera.kinematics.instance_kinematics`.
INSTANCE_KINEMATICS_COLUMNS = ("first_pos", "first_mom", "last_pos",
                               "last_mom")


def fragment_le(particles, frag_groups):
    """
    ``{particle_id: bool}``: whether the particle's points are LE.

    Decided by the fragment the particle ended up in, not by the particle:
    see the module docstring.  A particle in no fragment falls back to its
    own ``sem_type``.
    """
    le_frag = {g.rep_id: g.sem_type == _LE_SEM.value for g in frag_groups}
    frag_of = _group_of(frag_groups)
    return {int(p.id): (le_frag[frag_of[int(p.id)]] if int(p.id) in frag_of
                        else p.sem_type is _LE_SEM)
            for p in particles}


#: A group's identity captured at a point in time: which particle represents
#: it, which particles it contains, and how it was classified.
Group = namedtuple("Group", "rep_id member_ids sem_type")


def snapshot_groups(reps):
    """
    Capture the membership and classification of *reps* right now.

    This must be called at the correct moment, and the reason is worth
    spelling out: ``merge_em_showers`` mutates the surviving representatives
    **in place** and returns those same objects as the instances -- every
    instance object is also a fragment object.  So after step 2 a
    representative's ``member_ids`` and ``sem_type`` describe its *instance*,
    and the fragment values it used to hold are gone.  Reading fragment
    membership after the merge silently attributes most particles to the wrong
    fragment.

    Snapshot fragments before :func:`~pysupera.merge.merge_em_showers`, and
    instances after it.
    """
    return [Group(int(r.id),
                  [int(m) for m in (r.member_ids
                                    if r.member_ids is not None else [r.id])],
                  int(r.sem_type.value))
            for r in reps]


class EventLayout:
    """Result of :func:`build_layout` for one event."""

    __slots__ = ("order", "rows", "pc_offsets", "columns", "n_points",
                 "interactions", "row_of")

    def __init__(self, order, rows, pc_offsets, columns, n_points,
                 interactions=None, row_of=None):
        #: every particle, in point order -- defines the point array
        self.order = order
        #: indices into *order* of the particles actually written
        self.rows = rows
        #: fencepost into the point array, one entry per particle in *order*
        self.pc_offsets = pc_offsets
        #: per-written-row arrays, keyed by column name
        self.columns = columns
        self.n_points = n_points
        #: per-interaction arrays; ``particles.interaction_id`` indexes these
        self.interactions = interactions or {}
        #: ``{partitioner particle id: row}`` for the written particles; the
        #: row is the id written for it
        self.row_of = row_of or {}

    def to_rows(self, ids):
        """
        *ids* (partitioner particle ids) as written ids: each particle's row,
        ``-1`` for a negative id or a particle with no row.
        """
        ids = np.asarray(ids, dtype=np.int64)
        out = np.full(ids.shape, -1, dtype=np.int32)
        if not self.row_of or not ids.size:
            return out
        src = np.fromiter(self.row_of.keys(), dtype=np.int64, count=len(self.row_of))
        dst = np.fromiter(self.row_of.values(), dtype=np.int64, count=len(self.row_of))
        lut = np.full(int(max(src.max(), ids.max())) + 1, -1, dtype=np.int32)
        lut[src] = dst
        ok = ids >= 0
        out[ok] = lut[ids[ok]]
        return out

    def __repr__(self):
        return (f"EventLayout(order={len(self.order)}, rows={len(self.rows)}, "
                f"points={self.n_points})")


def _chain_top(pid, by_id, memo):
    """The particle a ``parent_id`` walk from *pid* ends on (its Geant4
    primary).  *memo* caches the answer for every particle walked through."""
    path, cur = [], pid
    while cur not in memo:
        path.append(cur)
        nxt = int(by_id[cur].parent_id)
        if nxt == cur or nxt not in by_id or nxt in path:
            memo[cur] = cur
            break
        cur = nxt
    top = memo[cur]
    for p in path:
        memo[p] = top
    return top


def _group_of(groups):
    """Map every member particle id to its group's representative id."""
    out = {}
    for g in groups:
        for m in g.member_ids:
            out[m] = g.rep_id
    return out


def _offsets(order, attr):
    """Fencepost over the per-particle arrays named *attr*, in *order*."""
    n = np.fromiter((len(getattr(p, attr, None) if getattr(p, attr, None)
                         is not None else ()) for p in order),
                    dtype=np.int64, count=len(order))
    out = np.zeros(len(order) + 1, dtype=np.int64)
    np.cumsum(n, out=out[1:])
    return out


class LayoutError(ValueError):
    """A group range that would not describe exactly its own members' rows."""


def _group_ranges(offsets, pos, frag_groups, inst_groups, is_le):
    """
    Every group's slice of one cloud, given its per-particle *offsets*.

    A group's members *with rows* are contiguous under the storage order, so
    min(start) / max(end) over them describes the block exactly.  Members
    without rows are left out: they still occupy a position, and one of an
    unwritten instance's fragments sorts under its own id, so counting it
    would stretch the range over whatever particles sit in between -- rows
    the group does not own.  A group with no rows at all gets (-1, -1).
    Returns ``(frag_rng, inst_rng, inst_split)``; ``inst_split`` is where an
    instance's LE run starts, its end when it has none.
    """
    def _span(members):
        """Range covering *members*' rows, or (-1, -1) when they have none."""
        idx = [pos[m] for m in members
               if m in pos and offsets[pos[m] + 1] > offsets[pos[m]]]
        if not idx:
            return (-1, -1)
        lo, hi = min(idx), max(idx)
        return (int(offsets[lo]), int(offsets[hi + 1]))

    frag_rng = {g.rep_id: _span(g.member_ids) for g in frag_groups}
    inst_rng = {g.rep_id: _span(g.member_ids) for g in inst_groups}
    # Where the LE block starts inside an instance; == its end when the
    # instance has no LE rows at all, and -1 when it has no rows.
    inst_split = {}
    for g in inst_groups:
        s, e = inst_rng[g.rep_id]
        le_span = _span([m for m in g.member_ids if is_le[m]])
        inst_split[g.rep_id] = (-1 if s < 0 else e if le_span[0] < 0
                                else le_span[0])
    _check_ranges(offsets, pos, frag_groups, inst_groups, is_le,
                  frag_rng, inst_rng, inst_split)
    return frag_rng, inst_rng, inst_split


def _check_ranges(offsets, pos, frag_groups, inst_groups, is_le,
                  frag_rng, inst_rng, inst_split):
    """
    Raise unless every range holds exactly its own members' rows.

    Contiguity is what makes a (start, end) pair enough, and it rests on the
    storage order keeping each group together -- an assumption, not a law:
    a group whose members sort apart (members of two interactions, say)
    would get a range spanning other particles' rows.  Comparing each width
    with the members' own counts catches every such case, and costs one
    pass over data already in hand.
    """
    def own(members, le=None):
        return sum(int(offsets[pos[m] + 1] - offsets[pos[m]])
                   for m in members
                   if m in pos and (le is None or is_le[m] is le))

    def width(r):
        return r[1] - r[0] if r[0] >= 0 else 0

    for g in frag_groups:
        sides = {is_le[m] for m in g.member_ids if m in is_le}
        if len(sides) > 1:
            raise LayoutError(
                f"fragment {g.rep_id} mixes LE and non-LE members, but LE is "
                f"decided per fragment.")
        r = frag_rng[g.rep_id]
        if width(r) != own(g.member_ids):
            raise LayoutError(
                f"fragment {g.rep_id}: range {r} holds {width(r)} rows but "
                f"its members own {own(g.member_ids)} -- they are not "
                f"contiguous in the storage order.")
    for g in inst_groups:
        (s, e), sp = inst_rng[g.rep_id], inst_split[g.rep_id]
        got = ((sp - s, e - sp) if s >= 0 else (0, 0))
        want = (own(g.member_ids, False), own(g.member_ids, True))
        if got != want:
            raise LayoutError(
                f"instance {g.rep_id}: ranges hold {got} (non-LE, LE) rows "
                f"but its members own {want} -- they are not contiguous in "
                f"the storage order.")


def build_layout(particles, frag_groups, inst_groups, vertices=None,
                 keep=(), kinematics=None, inst_kinematics=None,
                 frag_kinematics=None, drift_geometry=None):
    """
    Decide storage order, row selection and group ranges for one event.

    Parameters
    ----------
    particles : list of Particle
        Every particle in the event.  All of their points are stored, whether
        or not the particle itself gets a row -- the charge belongs to the
        event regardless of which representative owns it.
    frag_groups, inst_groups : list of Group
        Step-1 and step-2 groups from :func:`snapshot_groups`, taken before
        and after ``merge_em_showers`` respectively -- see that function for
        why the timing matters.  *inst_groups* should already be filtered to
        the instances being written; ordering still uses every fragment, so
        the nesting stays complete even when rows are dropped.
    vertices : structured ndarray or None
        The event's vertices, as the reader read them.  Interactions that no
        stored particle references are dropped and the survivors renumbered,
        so ``interaction_id`` is a direct row index into the interactions
        table rather than a value that has to be searched for.
    keep : iterable of int
        Particle ids that must get a row whatever their points -- the
        fragments and instances something else refers to (hit_labels).
    kinematics : dict or None
        The reader's ``last_kinematics``: ``mass`` and every
        :data:`TRACK_KINEMATICS_COLUMNS` entry per input particle, joined to
        the rows on ``geant4_trackid``.  The pieces defragmentation splits
        off a track share its Geant4 particle, and so these.  Rows it does
        not cover -- and every row when it is None -- get NaN.
    inst_kinematics : dict or None
        ``{instance rep id: {name: (4,)}}`` for the
        :data:`INSTANCE_KINEMATICS_COLUMNS`, from
        :func:`pysupera.kinematics.instance_kinematics`.  Instance rows
        take them.
    frag_kinematics : dict or None
        The same per fragment, ``{fragment rep id: {name: (4,)}}``, made by
        the same function from the fragments.  A fragment row that heads no
        written instance takes them; an instance row keeps its instance's.
        Every other row gets NaN.
    drift_geometry : pysupera.nominal.DriftGeometry or None
        The readout geometry the nominal-frame columns (``first_pos_nominal``,
        ``last_pos_nominal``, ``vertex_nominal`` and their volume / status)
        are made with, from each endpoint's own 4-vector.  None (no readout:
        not a JAXTPC input) leaves them NaN with status ``no geometry``.

    Returns
    -------
    EventLayout
    """
    by_id = {int(p.id): p for p in particles}
    frag_of = _group_of(frag_groups)
    inst_of = _group_of(inst_groups)
    kept_inst_ids = {g.rep_id for g in inst_groups}

    # ---- ordering: interaction > instance > LE > fragment > particle ------
    # LE-ness sorts *between* instance and fragment, so each instance becomes
    # a non-LE block followed by an LE block.  That makes "the non-LE points of
    # this instance" -- the query panoptic training issues most -- a single
    # contiguous slice instead of a mask, and removes the need for any
    # per-point label: LE-ness is implied by position relative to the split.
    # LE is decided per fragment, so a fragment stays one run.
    is_le = fragment_le(particles, frag_groups)

    # Points belong to the interaction of the group that owns them, not of
    # the particle that deposited them.  The two differ only when a
    # proximity merge (AbsorbLEScatter, CombineLEScatters) took a particle
    # from one interaction into a representative from another: its points
    # are then the representative's, and are stored with them.  The
    # particle itself keeps its own interaction -- see the row order below.
    def group_interaction(pid):
        rep = inst_of[pid] if pid in inst_of else frag_of.get(pid, pid)
        return int(by_id[rep if rep in by_id else pid]._interaction_id)

    point_inter = {int(p.id): group_interaction(int(p.id)) for p in particles}

    def sort_key(p):
        pid = int(p.id)
        return (point_inter[pid],
                inst_of.get(pid, pid),
                is_le[pid],
                frag_of.get(pid, pid),
                pid)

    order = sorted(particles, key=sort_key)
    pos = {int(p.id): k for k, p in enumerate(order)}

    pc_offsets = _offsets(order, "point_cloud")
    frag_rng, inst_rng, inst_split = _group_ranges(
        pc_offsets, pos, frag_groups, inst_groups, is_le)

    frag_count = {g.rep_id: len(g.member_ids) for g in frag_groups}
    inst_count = {g.rep_id: len(g.member_ids) for g in inst_groups}

    # ---- row selection ----------------------------------------------------
    # Representatives that carry points, every kept instance, and the full
    # ancestry of those instances so their history is walkable.
    frag_ids = {g.rep_id for g in frag_groups}
    visible = {g.rep_id for g in frag_groups
               if frag_rng[g.rep_id][1] > frag_rng[g.rep_id][0]}
    visible |= {i for i in kept_inst_ids
                if inst_rng[i][1] > inst_rng[i][0]}

    ancestry = set()
    for iid in kept_inst_ids:
        cur, seen = iid, set()
        while cur in by_id and cur not in seen:
            seen.add(cur)
            ancestry.add(cur)
            nxt = int(by_id[cur].parent_id)
            if nxt == cur:
                break
            cur = nxt

    keep = (visible | kept_inst_ids | ancestry
            | {int(i) for i in keep}) & set(by_id)
    # Every other row -- an LE blob, a fragment heading no instance -- gets
    # its Geant4 primary's row (only that one, not the chain between), so
    # parent_id == id marks exactly the Geant4 primaries: a row whose
    # primary has no row would otherwise be self-parented.
    top = {}
    keep |= {_chain_top(i, by_id, top) for i in keep - ancestry}
    # Rows go by each particle's *own* interaction, so an interaction's rows
    # stay contiguous (part_start/part_end) even when some of its particles'
    # points were absorbed into another interaction's group.  Within an
    # interaction, point order.
    rows = sorted((pos[i] for i in keep),
                  key=lambda k: (int(order[k]._interaction_id), k))
    row_ids = [int(order[k].id) for k in rows]
    row_set = set(row_ids)

    # ---- parent redirection ------------------------------------------------
    def nearest_stored_parent(pid):
        cur, seen = int(by_id[pid].parent_id), set()
        while cur in by_id and cur not in seen:
            seen.add(cur)
            if cur in row_set and cur != pid:
                return cur
            nxt = int(by_id[cur].parent_id)
            if nxt == cur:
                break
            cur = nxt
        return pid                      # no stored ancestor -> a primary here

    def g4_parent_trackid(pid):
        """Track ID of the real direct parent, -1 when it is the particle itself."""
        q = by_id[pid]
        par = int(q.parent_id)
        if par == pid or par not in by_id:
            return -1
        return int(getattr(by_id[par], "geant4_id", par))

    def g4_parent_pdg(pid):
        q = by_id[pid]
        par = int(q.parent_id)
        if par == pid or par not in by_id:
            return -1
        return int(by_id[par].pdg)

    def col(fn, dtype=np.int32):
        return np.fromiter((fn(int(order[k].id)) for k in rows),
                           dtype=dtype, count=len(rows))

    frag_sem = {g.rep_id: g.sem_type for g in frag_groups}
    inst_sem = {g.rep_id: g.sem_type for g in inst_groups}
    sem = lambda gid, table: table.get(gid, -1)

    columns = {
        "id":               col(lambda i: i),
        "geant4_trackid":   col(lambda i: int(getattr(by_id[i], "geant4_id", i))),
        "parent_id":        col(nearest_stored_parent),
        "pdg":              col(lambda i: int(by_id[i].pdg)),
        # parent_pdg describes whatever parent_id points at, so the two always
        # name the same particle.  The *true* Geant4 parent -- usually not
        # stored, since only ~17% of particles are -- is kept alongside.
        "parent_pdg":       col(lambda i: int(by_id[nearest_stored_parent(i)].pdg)),
        "geant4_parent_trackid": col(g4_parent_trackid),
        "geant4_parent_pdg":     col(g4_parent_pdg),
        "interaction_id":   col(lambda i: int(by_id[i]._interaction_id)),
        "interaction_type": col(lambda i: int(by_id[i]._interaction_type)),
        "sem_type":         col(lambda i: int(by_id[i].sem_type.value), np.int8),
        "pc_start":         col(lambda i: int(pc_offsets[pos[i]])),
        "pc_end":           col(lambda i: int(pc_offsets[pos[i] + 1])),
        # group columns: valid where *_id == id
        "frag_id":          col(lambda i: i if i in frag_ids else -1),
        "frag_sem_type":    col(lambda i: sem(i, frag_sem), np.int8),
        # One run: the fragment is wholly LE (frag_sem_type kLEScatter) or not.
        "frag_pc_start":    col(lambda i: frag_rng.get(i, (-1, -1))[0], np.int64),
        "frag_pc_end":      col(lambda i: frag_rng.get(i, (-1, -1))[1], np.int64),
        "frag_merge_count": col(lambda i: frag_count.get(i, -1)),
        "inst_id":          col(lambda i: i if i in kept_inst_ids else -1),
        "inst_sem_type":    col(lambda i: sem(i, inst_sem), np.int8),
        # Three fenceposts: non-LE in [start, le_start), LE in [le_start, end).
        "inst_pc_start":    col(lambda i: inst_rng.get(i, (-1, -1))[0], np.int64),
        "inst_pc_le_start": col(lambda i: inst_split.get(i, -1), np.int64),
        "inst_pc_end":      col(lambda i: inst_rng.get(i, (-1, -1))[1], np.int64),
        "inst_merge_count": col(lambda i: inst_count.get(i, -1)),
    }

    # ---- kinematics ----------------------------------------------------------
    # start/end per Geant4 particle, so every piece of a split track carries
    # its track's; first/last per instance, on instance rows.
    n_rows = len(rows)
    columns["mass"] = np.full(n_rows, np.nan, dtype=np.float64)
    for name in KINEMATICS_COLUMNS:
        columns[name] = np.full((n_rows, 4), np.nan, dtype=np.float64)
    if kinematics is not None and n_rows:
        k_of = {int(t): k for k, t in enumerate(kinematics["geant4_trackid"])}
        src = np.fromiter(
            (k_of.get(int(getattr(by_id[int(order[r].id)], "geant4_id",
                                  order[r].id)), -1) for r in rows),
            dtype=np.int64, count=n_rows)
        hit = src >= 0
        columns["mass"][hit] = np.asarray(kinematics["mass"],
                                          dtype=np.float64)[src[hit]]
        for name in TRACK_KINEMATICS_COLUMNS:
            columns[name][hit] = np.asarray(kinematics[name],
                                            dtype=np.float64)[src[hit]]
    # One set of columns for both levels: a row heading an instance holds
    # its instance's, any other fragment row its fragment's.  An instance's
    # head fragment is the whole instance unless the instance holds other
    # non-LE fragments, so little is lost by not storing it twice.
    for k, rid in enumerate(row_ids):
        if rid in kept_inst_ids:
            ik = (inst_kinematics or {}).get(rid)
        elif rid in frag_ids:
            ik = (frag_kinematics or {}).get(rid)
        else:
            ik = None
        if ik is None:
            continue
        for name in INSTANCE_KINEMATICS_COLUMNS:
            columns[name][k] = ik[name]
    # The instance a fragment belongs to, stated rather than left to be
    # inferred from where its points sit: hit_labels names fragments and
    # instances, and a reader should not need the point ranges to join them.
    columns["frag_inst_id"] = col(
        lambda i: inst_of.get(i, -1) if i in frag_ids else -1)
    # ancestor_id follows the *redirected* parents, so the chain a reader walks and
    # the root it is told to expect agree.  Memoised along each chain: O(n).
    row_index = {pid: k for k, pid in enumerate(row_ids)}
    parents = columns["parent_id"]
    root: dict = {}

    def resolve_ancestor(pid):
        chain, cur, seen = [], pid, set()
        while True:
            if cur in root:
                answer = root[cur]
                break
            if cur in seen:
                answer = cur                  # cycle: treat as its own root
                break
            seen.add(cur)
            chain.append(cur)
            nxt = int(parents[row_index[cur]])
            if nxt == cur:
                answer = cur
                break
            cur = nxt
        for c in chain:
            root[c] = answer
        return answer

    columns["ancestor_id"] = np.fromiter((resolve_ancestor(i) for i in row_ids),
                                     dtype=np.int32, count=len(row_ids))

    # ---- group parent pointers --------------------------------------------
    # The nearest *stored* ancestor that heads a group at this level, skipping
    # the row's own group: when a rep's parent was merged into the rep's own
    # shower, answering with itself would dead-end the production history.
    # Self means "no parent group here", matching the primary convention.
    def group_parent(level_col):
        heads = {int(i): int(i) for i, g in zip(row_ids, columns[level_col])
                 if int(g) == int(i)}
        out = []
        for i in row_ids:
            cur, seen, ans = int(columns["parent_id"][row_index[i]]), set(), i
            while cur not in seen:
                seen.add(cur)
                if cur in heads and cur != i:
                    ans = cur
                    break
                nxt = int(columns["parent_id"][row_index[cur]])
                if nxt == cur:
                    break
                cur = nxt
            out.append(ans)
        return np.asarray(out, dtype=np.int32)

    columns["frag_parent_id"] = group_parent("frag_id")
    columns["inst_parent_id"] = group_parent("inst_id")

    # ---- interactions ------------------------------------------------------
    # Keep only interactions some stored particle belongs to, renumber them,
    # and rewrite interaction_id to the new row index.  Points are ordered by
    # their group's interaction first and rows by their own, so each
    # interaction's points and rows are both contiguous.
    live = sorted({int(v) for v in columns["interaction_id"] if v >= 0})
    remap = {old: new for new, old in enumerate(live)}
    columns["interaction_id"] = np.fromiter(
        (remap.get(int(v), -1) for v in columns["interaction_id"]),
        dtype=np.int32, count=len(row_ids))

    interactions: dict = {}
    if live:
        int_of_order = np.fromiter(
            (point_inter[int(p.id)] for p in order),
            dtype=np.int64, count=len(order))
        part_start, part_end = [], []
        pc_start, pc_end = [], []
        for old in live:
            idx = np.flatnonzero(int_of_order == old)
            if len(idx):
                lo, hi = int(idx[0]), int(idx[-1])
                pc_start.append(int(pc_offsets[lo]))
                pc_end.append(int(pc_offsets[hi + 1]))
            else:
                # Every point of this interaction went to another's group;
                # its particles are still stored, its points are elsewhere.
                pc_start.append(-1); pc_end.append(-1)
            rws = [k for k, r in enumerate(rows)
                   if int(order[r]._interaction_id) == old]
            part_start.append(rws[0] if rws else -1)
            part_end.append(rws[-1] + 1 if rws else -1)
        interactions = {
            # interaction_id is the dense index particles refer to;
            # vertex_id is the surviving link to the EDepSim vertex row.
            "interaction_id": np.arange(len(live), dtype=np.int32),
            "vertex_id":  np.asarray(live, dtype=np.int32),
            "pc_start":   np.asarray(pc_start, dtype=np.int64),
            "pc_end":     np.asarray(pc_end, dtype=np.int64),
            "part_start": np.asarray(part_start, dtype=np.int32),
            "part_end":   np.asarray(part_end, dtype=np.int32),
        }
        for name, col in (("x", "x"), ("y", "y"), ("z", "z"), ("time", "t"),
                          ("energy_sum", "energy_sum"), ("ke_sum", "ke_sum")):
            if vertices is not None and col in (vertices.dtype.names or ()):
                interactions[name] = np.asarray(
                    [float(vertices[col][o]) for o in live], dtype=np.float32)
            else:
                interactions[name] = np.full(len(live), np.nan, dtype=np.float32)

        # reaction is a free-text generator label; carried through verbatim.
        if vertices is not None and "reaction" in (vertices.dtype.names or ()):
            interactions["reaction"] = np.array(
                [(vertices["reaction"][o].decode()
                  if isinstance(vertices["reaction"][o], bytes)
                  else str(vertices["reaction"][o])) for o in live],
                dtype=object)
        else:
            interactions["reaction"] = np.array([""] * len(live), dtype=object)

    # ---- ids become rows ----------------------------------------------------
    # Every id column so far holds partitioner ids, and every one of them
    # names a written row (the row selection keeps whatever they point at).
    # Rewrite them to row indices, so an id indexes the event's rows.
    for name in ID_COLUMNS:
        v = columns[name]
        missing = {int(x) for x in v if x >= 0 and int(x) not in row_index}
        if missing:
            raise LayoutError(
                f"{name} names particles with no row: {sorted(missing)[:10]}")
        columns[name] = np.fromiter(
            (row_index[int(x)] if x >= 0 else -1 for x in v),
            dtype=np.int32, count=len(v))

    from .nominal import add_nominal_columns
    add_nominal_columns(columns, interactions, drift_geometry)

    return EventLayout(order, rows, pc_offsets, columns, int(pc_offsets[-1]),
                       interactions, row_of=row_index)
