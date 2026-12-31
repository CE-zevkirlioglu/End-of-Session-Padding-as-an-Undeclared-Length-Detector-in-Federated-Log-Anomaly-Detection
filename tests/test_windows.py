import numpy as np
import pytest

from fllog.parsing import PAD_ID
from fllog.windows import SessionStore, WindowSet


def store(seqs, labels=None):
    lens = [len(s) for s in seqs]
    return SessionStore(
        events=np.array([e for s in seqs for e in s], dtype=np.int32),
        offsets=np.concatenate(([0], np.cumsum(lens))).astype(np.int64),
        labels=np.array(labels or [0] * len(seqs), dtype=np.int8),
        splits=np.array(["train"] * len(seqs), dtype=object),
    )


def rows(ws):
    x, n, y, sid = ws.batch(np.arange(len(ws)))
    return [(x[i].tolist(), int(n[i]), int(y[i]), int(sid[i])) for i in range(len(ws))]


def test_short_session_kept_and_left_padded():
    ws = WindowSet(store([[5, 6, 7]]), np.array([0]), window_size=4, mode="masked")
    assert rows(ws) == [([0, 0, 0, 5], 1, 6, 0), ([0, 0, 5, 6], 2, 7, 0)]


def test_context_is_last_W_events_in_long_session():
    ws = WindowSet(store([[2, 3, 4, 5, 6, 7]]), np.array([0]), window_size=3, mode="masked")
    r = rows(ws)
    assert len(r) == 5                                   # targets t = 2 … 6
    assert r[0] == ([0, 0, 2], 1, 3, 0)
    assert r[2] == ([2, 3, 4], 3, 5, 0)                   # first sample with full context
    assert r[4] == ([4, 5, 6], 3, 7, 0)                   # the window slides by 1 step


def test_window_does_not_cross_session_boundary():
    ws = WindowSet(store([[2, 3], [9, 8, 7]]), np.array([0, 1]), window_size=4, mode="masked")
    r = rows(ws)
    assert r == [([0, 0, 0, 2], 1, 3, 0), ([0, 0, 0, 9], 1, 8, 1), ([0, 0, 9, 8], 2, 7, 1)]
    # events (2, 3) of the first session do not leak into the context of the second
    assert all(2 not in x and 3 not in x for x, _, _, s in r if s == 1)


def test_masked_protocol_never_targets_pad_and_single_event_session_gives_no_sample():
    st = store([[5], [5, 6, 7], [2, 3, 4, 5, 6, 7, 8]])
    ws = WindowSet(st, np.arange(3), window_size=4, mode="masked")
    assert (ws.targets() != PAD_ID).all()
    assert 0 not in set(rows_sid(ws))                     # no sample from a single-event session
    assert len(ws) == 0 + 2 + 6


def rows_sid(ws):
    return ws.batch(np.arange(len(ws)))[3].tolist()


def test_padding_inclusive_protocol_adds_end_of_session_sample_to_short_session():
    st = store([[5], [5, 6, 7], [2, 3, 4, 5, 6, 7, 8]])
    m = WindowSet(st, np.arange(3), window_size=4, mode="masked")
    p = WindowSet(st, np.arange(3), window_size=4, mode="padding_included")
    extra = rows(p)[len(m):]
    assert rows(p)[:len(m)] == rows(m)                    # samples with a real target are the same under both protocols
    assert extra == [([0, 0, 0, 5], 1, PAD_ID, 0), ([0, 5, 6, 7], 3, PAD_ID, 1)]   # sessions with L ≤ W only
    assert p.stats()["pad_target_samples"] == 2 and m.stats()["pad_target_samples"] == 0


def test_length_is_real_event_count_and_mask_consistent():
    st = store([[2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]])
    ws = WindowSet(st, np.array([0]), window_size=10, mode="masked")
    x, n, y, _ = ws.batch(np.arange(len(ws)))
    assert ((x != PAD_ID).sum(axis=1) == n).all()
    # PADs are always on the left: real events are right-aligned
    for row, k in zip(x, n):
        assert (row[:10 - k] == PAD_ID).all() and (row[10 - k:] != PAD_ID).all()
    assert n.tolist() == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10]


def test_statistics():
    st = store([[5, 6, 7], [2, 3, 4, 5, 6, 7, 8]])
    s = WindowSet(st, np.arange(2), window_size=4, mode="masked").stats()
    assert s["sessions"] == 2 and s["short_sessions"] == 1 and s["samples"] == 8
    assert s["partial_context_samples"] == 2 + 3 and s["full_context_samples"] == 3
    assert s["pad_cells"] == (3 + 2) + (3 + 2 + 1) and s["input_cells"] == 32
    assert s["context_length_distribution"] == [2, 2, 1, 3]


def test_bulk_extraction_matches_one_by_one():
    rng = np.random.default_rng(0)
    seqs = [rng.integers(2, 30, size=int(n)).tolist() for n in rng.integers(1, 40, size=50)]
    st = store(seqs)
    for mode in ("masked", "padding_included"):
        ws = WindowSet(st, np.arange(50), window_size=10, mode=mode)
        expected = []
        for s, seq in enumerate(seqs):
            for t in range(1, len(seq)):
                ctx = seq[max(0, t - 10):t]
                expected.append(([0] * (10 - len(ctx)) + ctx, len(ctx), seq[t], s))
        if mode == "padding_included":
            for s, seq in enumerate(seqs):
                if len(seq) <= 10:
                    expected.append(([0] * (10 - len(seq)) + seq, len(seq), 0, s))
        assert rows(ws) == expected
    with pytest.raises(ValueError):
        WindowSet(st, np.arange(2), mode="unknown")
