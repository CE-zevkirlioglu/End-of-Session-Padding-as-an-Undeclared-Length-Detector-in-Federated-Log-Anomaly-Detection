"""Windowing: next-event prediction samples from sessions.

Every sample is a triple (x, length, y):
  x        the last W events; with fewer than W predecessors it is LEFT-padded with PAD (0)
  length   number of real (non-PAD) events in x; the mask is derived from it
  y        the event to predict

The two protocols share the same sample set; the only difference is how PAD is treated:

  "masked"
      Targets: every real event with at least one predecessor (t = 2 … L).
      PAD only brings the tensor to equal length. It does not enter the model, is never a target
      and takes no part in the loss or the metric. A single-event session produces no sample.

  "padding_included" (imitates the common practice in the literature)
      The samples above plus, for every session shorter than the window (L ≤ W), one end-of-session
      sample whose target is PAD. PAD is an ordinary symbol: it enters the model as input,
      can be a target and takes part in the loss and the metric.

Samples are not stored one by one in memory; target positions are stored and windows are extracted
in bulk (vectorised). No window crosses a session boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np

from .parsing import PAD_ID, UNK_ID

MODES = ("masked", "padding_included")


@dataclass
class SessionStore:
    """Sessions of one dataset: flat event array + session boundaries."""

    events: np.ndarray    # int32, the events of all sessions one after another
    offsets: np.ndarray   # int64, length = number of sessions + 1
    labels: np.ndarray    # int8, 1 = anomalous
    splits: np.ndarray    # object/text: train | validation | test

    @property
    def lengths(self) -> np.ndarray:
        return np.diff(self.offsets)

    def __len__(self) -> int:
        return len(self.offsets) - 1

    @classmethod
    def from_parquet(cls, path) -> "SessionStore":
        import pyarrow.parquet as pq

        tbl = pq.read_table(path, columns=["label", "split", "events"])
        ev = tbl["events"].combine_chunks()
        return cls(
            events=ev.values.to_numpy().astype(np.int32, copy=False),
            offsets=ev.offsets.to_numpy().astype(np.int64),
            labels=tbl["label"].to_numpy().astype(np.int8),
            splits=np.asarray(tbl["split"].to_pylist(), dtype=object),
        )

    def select(self, split: str, normal_only: bool = False) -> np.ndarray:
        """Indices of the sessions of a split (optionally normal sessions only)."""
        m = self.splits == split
        if normal_only:
            m &= self.labels == 0
        return np.flatnonzero(m)


class WindowSet:
    """Next-event samples of the selected sessions."""

    def __init__(self, store: SessionStore, sessions: np.ndarray, window_size: int = 10, mode: str = "masked"):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}: {mode!r}")
        self.store, self.W, self.mode = store, int(window_size), mode
        self.sessions = np.asarray(sessions, dtype=np.int64)
        L = store.lengths[self.sessions]
        starts = store.offsets[self.sessions]

        # real targets: t = 2 … L  →  L − 1 samples per session
        n_real = np.maximum(L - 1, 0)
        first = np.concatenate(([0], np.cumsum(n_real)[:-1]))
        total = int(n_real.sum())
        within = np.arange(total, dtype=np.int64) - np.repeat(first, n_real)
        pos = np.repeat(starts + 1, n_real) + within
        sid = np.repeat(self.sessions, n_real)
        is_end = np.zeros(total, dtype=bool)

        if mode == "padding_included":
            short = L <= self.W                       # sessions that cannot form a full window + target
            pos = np.concatenate((pos, starts[short] + L[short]))
            sid = np.concatenate((sid, self.sessions[short]))
            is_end = np.concatenate((is_end, np.ones(int(short.sum()), dtype=bool)))

        self.pos, self.sid, self.is_end = pos, sid, is_end

    def __len__(self) -> int:
        return len(self.pos)

    @property
    def context_lengths(self) -> np.ndarray:
        """Number of real predecessors of every sample (1 … W)."""
        return np.minimum(self.pos - self.store.offsets[self.sid], self.W)

    def batch(self, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(x [B×W], length [B], y [B], session number [B]) for the given sample indices."""
        idx = np.asarray(idx, dtype=np.int64)
        p = self.pos[idx]
        sid = self.sid[idx]
        start = self.store.offsets[sid]
        ctx = p[:, None] - self.W + np.arange(self.W, dtype=np.int64)[None, :]
        valid = ctx >= start[:, None]
        ev = self.store.events
        x = np.where(valid, ev[np.clip(ctx, 0, len(ev) - 1)], PAD_ID).astype(np.int64)
        y = np.where(self.is_end[idx], PAD_ID, ev[np.clip(p, 0, len(ev) - 1)]).astype(np.int64)
        return x, valid.sum(axis=1).astype(np.int64), y, sid

    def targets(self) -> np.ndarray:
        """Targets of all samples."""
        ev = self.store.events
        return np.where(self.is_end, PAD_ID, ev[np.clip(self.pos, 0, len(ev) - 1)])

    def iter_batches(self, batch_size: int, shuffle: bool = False, rng: np.random.Generator | None = None) -> Iterator[tuple]:
        order = np.arange(len(self))
        if shuffle:
            (rng or np.random.default_rng()).shuffle(order)
        for i in range(0, len(order), batch_size):
            yield self.batch(order[i:i + batch_size])

    def stats(self) -> dict:
        """Windowing statistics (padded sessions and the share of PAD positions are reported)."""
        L = self.store.lengths[self.sessions]
        c = self.context_lengths
        y = self.targets()
        n = len(self)
        ev, off = self.store.events, self.store.offsets
        # samples with at least one UNK in the context: from the cumulative UNK count
        cum_unk = np.concatenate(([0], np.cumsum(ev == UNK_ID)))
        ctx_unk = (cum_unk[self.pos] - cum_unk[self.pos - c]) > 0
        return {
            "sessions": int(len(L)),
            "short_sessions": int((L <= self.W).sum()),
            "single_event_sessions": int((L <= 1).sum()),
            "samples": n,
            "pad_target_samples": int(self.is_end.sum()),
            "partial_context_samples": int((c < self.W).sum()),
            "full_context_samples": int((c == self.W).sum()),
            "pad_cells": int((self.W - c).sum()),
            "input_cells": int(n * self.W),
            "unk_target_samples": int((y == UNK_ID).sum()),
            "samples_with_unk_in_context": int(ctx_unk.sum()),
            "context_length_distribution": np.bincount(c, minlength=self.W + 1)[1:].tolist(),
        }
