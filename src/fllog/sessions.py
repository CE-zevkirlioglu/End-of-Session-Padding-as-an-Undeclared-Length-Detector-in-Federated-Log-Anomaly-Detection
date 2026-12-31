"""Sessionization, splitting, and Drain on training data only.

HDFS: the lines of one blk_id form a session; the split is random at session level.
BGL : (rack, fixed 6-hour window) is a session; the split is chronological. The first 70% of the lines
      are the training period (validation is drawn at random within it); the rest is test, and the windows
      after the date at which concept drift starts form a separate drift slice.
On both datasets Drain is trained only on the messages of the training split; templates unseen in training
are mapped to the UNK id in validation and test (which prevents data leakage).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .parsing import UNK_ID, DrainParser

SPLITS = ("train", "validation", "test", "drift")


def group_by_key(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Groups lines by key; the original line order is kept within a group.

    Returns: (order, starts, lengths, unique_keys). ``order[starts[i] : starts[i] + lengths[i]]``
    are the line indices of group i (in increasing order).
    """
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    change = np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1
    starts = np.concatenate(([0], change)).astype(np.int64)
    lengths = np.diff(np.concatenate((starts, [len(keys)]))).astype(np.int64)
    return order, starts, lengths, sorted_keys[starts]


def reorder_groups(order: np.ndarray, starts: np.ndarray, lengths: np.ndarray, perm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Arranges the groups in ``perm`` order; returns (line indices, new offsets)."""
    new_len = lengths[perm]
    offsets = np.concatenate(([0], np.cumsum(new_len))).astype(np.int64)
    idx = np.repeat(starts[perm] - offsets[:-1], new_len) + np.arange(offsets[-1])
    return order[idx], offsets


def stratified_split(labels: np.ndarray, fractions: Sequence[float], rng: np.random.Generator) -> np.ndarray:
    """Random split stratified by label. Returned array: 0 train, 1 validation, 2 test."""
    assert abs(sum(fractions) - 1.0) < 1e-9 and len(fractions) == 3
    split = np.empty(len(labels), dtype=np.int8)
    for lab in np.unique(labels):
        idx = np.flatnonzero(labels == lab)
        rng.shuffle(idx)
        n_train = int(round(fractions[0] * len(idx)))
        n_val = int(round(fractions[1] * len(idx)))
        split[idx[:n_train]] = 0
        split[idx[n_train:n_train + n_val]] = 1
        split[idx[n_train + n_val:]] = 2
    return split


def chronological_split(window_of_session: np.ndarray, lines_of_session: np.ndarray, fractions: Sequence[float]) -> tuple[np.ndarray, tuple[int, int]]:
    """Splits time windows chronologically by line count.

    Windows are scanned in time order; they are training until the cumulative line share reaches
    ``fractions[0]``, then validation for ``fractions[1]``, and the rest is test. All sessions of a
    window fall into the same split, so test comes after training in time.
    Returns: (split array, (first validation window, first test window)).
    """
    assert abs(sum(fractions) - 1.0) < 1e-9 and len(fractions) == 3
    windows = np.unique(window_of_session)
    per_window = np.zeros(len(windows), dtype=np.int64)
    np.add.at(per_window, np.searchsorted(windows, window_of_session), lines_of_session)
    share_before = np.concatenate(([0.0], np.cumsum(per_window)[:-1] / per_window.sum()))
    w_val = windows[np.searchsorted(share_before, fractions[0], side="left")]
    w_test = windows[np.searchsorted(share_before, fractions[0] + fractions[1], side="left")]
    split = np.where(window_of_session < w_val, 0, np.where(window_of_session < w_test, 1, 2)).astype(np.int8)
    return split, (int(w_val), int(w_test))


def period_split(window_of_session: np.ndarray, lines_of_session: np.ndarray, labels: np.ndarray, period_fraction: float,
                 val_within_period: float, drift_window: int | None, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """BGL split: training period (validation drawn at random within it) → test → drift slice.

    Windows are scanned in time order; the windows until the cumulative line share reaches
    ``period_fraction`` form the training period. A share ``val_within_period`` of the sessions of this
    period, random and stratified by label, goes to validation. The windows after the period are test (2);
    ``drift_window`` and later are the drift slice (3). Test and the drift slice come after the training
    period in time, so there is no leakage from the future.
    Returns: (split array, first test window).
    """
    windows = np.unique(window_of_session)
    per_window = np.zeros(len(windows), dtype=np.int64)
    np.add.at(per_window, np.searchsorted(windows, window_of_session), lines_of_session)
    share_before = np.concatenate(([0.0], np.cumsum(per_window)[:-1] / per_window.sum()))
    w_test = int(windows[np.searchsorted(share_before, period_fraction, side="left")])
    split = np.full(len(window_of_session), 2, dtype=np.int8)
    if drift_window is not None:
        assert drift_window > w_test, "The drift slice must start after test"
        split[window_of_session >= drift_window] = 3
    in_period = window_of_session < w_test
    split[in_period] = 0
    for lab in np.unique(labels[in_period]):
        idx = np.flatnonzero(in_period & (labels == lab))
        rng.shuffle(idx)
        split[idx[:int(round(val_within_period * len(idx)))]] = 1
    return split, w_test


def fit_drain_on_train(unique_msgs: Sequence[str], first_train_line: np.ndarray, depth: int, sim_th: float) -> tuple[np.ndarray, DrainParser]:
    """Trains Drain only on the unique messages seen in training and matches all messages.

    ``first_train_line[u]``: the line at which unique message u is first seen in the training split, or -1
    if it never occurs in training. Training messages are given in order of first appearance. The returned
    array holds the event id of every unique message; those that match no training template get UNK.
    """
    seen = np.flatnonzero(first_train_line >= 0)
    seen = seen[np.argsort(first_train_line[seen], kind="stable")]
    drain = DrainParser(depth=depth, sim_th=sim_th).fit(unique_msgs[u] for u in seen)
    event = np.full(len(unique_msgs), UNK_ID, dtype=np.int32)
    for u, msg in enumerate(unique_msgs):
        ev = drain.match(msg)
        if ev is not None:
            event[u] = ev
    return event, drain
