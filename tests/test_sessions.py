import numpy as np

from fllog.parsing import UNK_ID
from fllog.seed import make_rng
from fllog.sessions import chronological_split, fit_drain_on_train, group_by_key, period_split, reorder_groups, stratified_split


def test_grouping_keeps_line_order():
    keys = np.array([7, 3, 7, 7, 3, 9])
    order, starts, lengths, uniq = group_by_key(keys)
    groups = {int(k): order[s:s + n].tolist() for k, s, n in zip(uniq, starts, lengths)}
    assert groups == {3: [1, 4], 7: [0, 2, 3], 9: [5]}
    assert lengths.sum() == len(keys)


def test_reordering_groups():
    keys = np.array([7, 3, 7, 7, 3, 9])
    order, starts, lengths, uniq = group_by_key(keys)
    first_line = order[starts]                      # first line of every group
    perm = np.argsort(first_line)                   # order of first appearance: 7, 3, 9
    idx, offsets = reorder_groups(order, starts, lengths, perm)
    assert uniq[perm].tolist() == [7, 3, 9]
    assert [idx[offsets[i]:offsets[i + 1]].tolist() for i in range(3)] == [[0, 2, 3], [1, 4], [5]]


def test_stratified_split_ratios_and_disjointness():
    labels = np.array([0] * 900 + [1] * 100)
    split = stratified_split(labels, (0.7, 0.1, 0.2), make_rng(0, "t"))
    for lab, n in ((0, 900), (1, 100)):
        counts = [int(((labels == lab) & (split == s)).sum()) for s in range(3)]
        assert counts == [round(0.7 * n), round(0.1 * n), n - round(0.7 * n) - round(0.1 * n)]
    assert set(np.unique(split)) == {0, 1, 2}
    # the same seed gives the same split
    assert np.array_equal(split, stratified_split(labels, (0.7, 0.1, 0.2), make_rng(0, "t")))
    assert not np.array_equal(split, stratified_split(labels, (0.7, 0.1, 0.2), make_rng(1, "t")))


def test_chronological_split_keeps_time_order():
    # 10 windows, 2 sessions per window (two racks), 50 lines per session
    window = np.repeat(np.arange(10), 2)
    lines = np.full(20, 50)
    split, (w_val, w_test) = chronological_split(window, lines, (0.7, 0.1, 0.2))
    assert (w_val, w_test) == (7, 8)
    assert window[split == 0].max() < window[split == 1].min() <= window[split == 1].max() < window[split == 2].min()
    # sessions of the same window are in the same split
    for w in range(10):
        assert len(set(split[window == w])) == 1
    assert lines[split == 0].sum() == 700 and lines[split == 1].sum() == 100 and lines[split == 2].sum() == 200


def test_period_split_training_period_test_and_drift_slice():
    # 20 windows × 10 sessions, 10 lines per session; 2 anomalous sessions per window
    window = np.repeat(np.arange(20), 10)
    lines = np.full(200, 10)
    labels = np.tile(np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0]), 20)
    split, w_test = period_split(window, lines, labels, 0.7, 0.125, drift_window=17, rng=make_rng(0, "t"))
    assert w_test == 14
    assert set(np.unique(split[window < 14])) == {0, 1}            # training period: train + validation
    assert (split[(window >= 14) & (window < 17)] == 2).all()      # test
    assert (split[window >= 17] == 3).all()                        # drift slice
    # validation, stratified by label within the period: 12.5% of every label
    for lab, n in ((1, 28), (0, 112)):
        assert int(((split == 1) & (labels == lab)).sum()) == round(0.125 * n)
    # test and drift come after the training period in time
    assert window[np.isin(split, (0, 1))].max() < window[split == 2].min() <= window[split == 2].max() < window[split == 3].min()
    assert np.array_equal(split, period_split(window, lines, labels, 0.7, 0.125, 17, make_rng(0, "t"))[0])


def test_drain_trained_on_train_only_new_test_template_is_unk():
    msgs = [
        "Receiving block <BLK> src: <IP> dest: <IP>",             # in training
        "PacketResponder <NUM> for block <BLK> terminating",       # in training
        "Unexpected error trying to delete block <BLK>.",          # in test only
        "Receiving block <BLK> src: <IP> dest: <IP>".replace("Receiving", "Received") + " of size <NUM>",  # in test only, different length
    ]
    first_train_line = np.array([5, 2, -1, -1])
    event, drain = fit_drain_on_train(msgs, first_train_line, depth=4, sim_th=0.5)
    assert drain.num_templates == 2
    assert event[0] != UNK_ID and event[1] != UNK_ID and event[0] != event[1]
    assert event[2] == UNK_ID and event[3] == UNK_ID
    # training messages are given in order of first appearance: the message of line 2 is the first template
    assert event[1] < event[0]
