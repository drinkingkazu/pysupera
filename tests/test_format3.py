"""Format 3: step_deposit groups and the label layout."""
import types

import h5py
import numpy as np

from pysupera.io_v3 import COLUMNS, INTER_COLUMNS, LabelWriter, _DTYPE, _INTER_STR, _VEC4
from pysupera.readers.format3 import volume_groups


def test_volume_groups(tmp_path):
    with h5py.File(str(tmp_path / 'd.h5'), 'w') as f:
        g = f.create_group('entry_000000/volume_0')
        g['step_index'] = np.array([2, 1, 4, 2], 'u4')     # rows 2, 3, 7, 9
        g['group_runs'] = np.array([2, 1, 1], 'u2')
        rows, gid = volume_groups(g)
        assert rows.tolist() == [2, 3, 7, 9] and gid.tolist() == [1, 1, 2, 3]
        g['group_runs'][...] = [2, 1, 2]
        try:
            volume_groups(g)
            assert False
        except ValueError:
            pass


def test_label_layout(tmp_path):
    n = 3
    cols = {c: (np.arange(n * 4, dtype=float).reshape(n, 4) if c in _VEC4
                else np.arange(n).astype(_DTYPE[c])) for c in COLUMNS}
    inter = {c: ([b''] if c in _INTER_STR else np.zeros(1)) for c in INTER_COLUMNS}
    p = str(tmp_path / 'l.h5')
    with LabelWriter(p) as w:
        w.append_event(types.SimpleNamespace(columns=cols, interactions=inter, rows=range(n)))
        w.set_event_ids({'event_id': 1009, 'job_id': 1, 'job_event': 9})
        w.append_hit_labels([])
        # two volumes with 2 and 3 groups, each with its unused slot 0
        w.append_group_owners(np.array([-1, 5, 6, -1, 7, -1, 8]), np.array([0, 1, 0, 0, 0, 0, 1]), [0, 3])
    with h5py.File(p) as f:
        e = f['entry_000000']
        assert int(f['n_events'][()]) == 1 and 'points' not in f and 'hit_labels' not in f
        assert not any('pc_' in c for c in e['particles'])
        assert e['particles/start_pos'].dtype == np.float32
        assert e['volume_0/fragment_id'][()].tolist() == [5, 6]
        assert e['volume_1/fragment_id'][()].tolist() == [7, -1, 8]
        assert e['volume_1/is_le'][()].tolist() == [False, False, True]
        assert e['interactions/reaction'].dtype.kind == 'O' and e['interactions/reaction'][0] == b''
        assert 'track_id' in e['particles'] and 'parent_track_id' in e['particles']
        assert 'geant4_trackid' not in e['particles']
        assert dict(e.attrs) == {'event_id': 1009, 'job_id': 1, 'job_event': 9}


def test_two_hits_files_open_at_once():
    # a run over several inputs keeps every reader open
    import pysupera.readers.format3 as F
    a, b = (F.HitsFile.__new__(F.HitsFile) for _ in range(2))
    for h in (a, b):
        h._now = h._mem = None
        h._hits = h._pre = {'entry_000000': types.SimpleNamespace(attrs={})}
        h._hits = dict(h._hits, config=types.SimpleNamespace(attrs={'readout_type': 'wire'}))
        h.volumes = lambda key: []
        h.event_of = {'entry_000000': 0}
        h._truth = types.SimpleNamespace(step_columns=lambda i: {'track_id': np.zeros(0, 'i4')})
    for h in (a, b, a):
        assert 'entry_000000' in h._materialise('entry_000000').name
    a._mem.close()
    b._mem.close()


def test_label_entries_keep_the_input_numbering(tmp_path):
    """An input event left out leaves a gap, as in the JAXTPC files."""
    cols = {c: (np.zeros((1, 4)) if c in _VEC4 else np.zeros(1).astype(_DTYPE[c]))
            for c in COLUMNS}
    inter = {c: ([b''] if c in _INTER_STR else np.zeros(1)) for c in INTER_COLUMNS}
    p = str(tmp_path / 'l.h5')
    with LabelWriter(p) as w:
        for entry in (0, 2):
            w.append_event(types.SimpleNamespace(columns=cols, interactions=inter, rows=range(1)),
                           entry=entry)
    with h5py.File(p) as f:
        assert int(f['n_events'][()]) == 2
        assert sorted(k for k in f if k.startswith('entry_')) == ['entry_000000', 'entry_000002']
