"""Simple reference methods.

Frequency (unigram) rule: the rank of an event is its frequency rank in the normal training sessions
(0 = most frequent). A session is anomalous if the rank of its rarest event reaches g. The rule uses
no context and is a reference for what the context information of the LSTM adds.
"""

from __future__ import annotations

import numpy as np

from .parsing import UNK_ID
from .windows import SessionStore

NEVER_SEEN = 10_000


def unigram_ranks(store: SessionStore, train_sessions: np.ndarray, vocab_size: int) -> np.ndarray:
    L, off = store.lengths[train_sessions], store.offsets
    first = np.concatenate(([0], np.cumsum(L)[:-1]))
    idx = np.repeat(off[train_sessions] - first, L) + np.arange(int(L.sum()))
    freq = np.bincount(store.events[idx], minlength=vocab_size).astype(float)
    order = np.argsort(-freq, kind="stable")
    rank = np.empty(vocab_size, dtype=np.int64)
    rank[order] = np.arange(vocab_size)
    rank[freq == 0] = NEVER_SEEN
    rank[UNK_ID] = NEVER_SEEN
    return rank


def session_max_rank(store: SessionStore, sessions: np.ndarray, rank: np.ndarray) -> np.ndarray:
    """Rank of the rarest event in the session (over all events)."""
    L, off = store.lengths[sessions], store.offsets
    first = np.concatenate(([0], np.cumsum(L)[:-1]))
    idx = np.repeat(off[sessions] - first, L) + np.arange(int(L.sum()))
    out = np.full(len(sessions), -1, dtype=np.int64)
    np.maximum.at(out, np.repeat(np.arange(len(sessions)), L), rank[store.events[idx]])
    return out
