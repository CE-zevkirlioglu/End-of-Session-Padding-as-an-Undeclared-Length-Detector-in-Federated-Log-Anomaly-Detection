"""Non-IID partitioning.

The anomaly label in log data is binary, so Dirichlet is applied to the SESSION TYPE and not to the label.
Types come from k-means clustering of the event-frequency vectors of the normal training sessions (the
counterpart of different event repertoires such as a web server and a database server). Anomalous sessions
and validation/test sessions are assigned to the nearest type. For every type the client shares are drawn
from Dir(α) and the SAME shares are applied to the training, validation and test splits, so the test set of
every client comes from its own training distribution (personalised evaluation). The union of all clients is
the common global test set.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans

from .windows import SessionStore


def session_frequencies(store: SessionStore, sessions: np.ndarray, vocab_size: int) -> np.ndarray:
    """Event-frequency vector per session (rows sum to 1). A content profile independent of length."""
    sessions = np.asarray(sessions, dtype=np.int64)
    L = store.lengths[sessions]
    first = np.concatenate(([0], np.cumsum(L)[:-1]))
    idx = np.repeat(store.offsets[sessions] - first, L) + np.arange(int(L.sum()))
    rows = np.repeat(np.arange(len(sessions)), L)
    M = np.zeros((len(sessions), vocab_size), dtype=np.float32)
    np.add.at(M, (rows, store.events[idx]), 1.0)
    return M / np.maximum(M.sum(axis=1, keepdims=True), 1.0)


def fit_session_types(X: np.ndarray, n_types: int, seed: int = 0) -> np.ndarray:
    """Returns the k-means centroids; types are sorted from largest to smallest (T1 is the most populous)."""
    km = KMeans(n_clusters=n_types, n_init=10, random_state=seed).fit(X)
    order = np.argsort(-np.bincount(km.labels_, minlength=n_types), kind="stable")
    return km.cluster_centers_[order].astype(np.float32)


def assign_types(X: np.ndarray, centers: np.ndarray, chunk: int = 100_000) -> np.ndarray:
    """Assigns every session to the nearest centroid (Euclidean)."""
    out = np.empty(len(X), dtype=np.int8)
    c2 = (centers ** 2).sum(axis=1)[None, :]
    for i in range(0, len(X), chunk):
        x = X[i:i + chunk]
        out[i:i + chunk] = np.argmin(c2 - 2.0 * x @ centers.T, axis=1)
    return out


def _deal(idx: np.ndarray, proportions: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Distributes the sessions in idx to clients according to the given shares; returns the array of client numbers."""
    idx = idx.copy()
    rng.shuffle(idx)
    cuts = np.round(np.cumsum(proportions) * len(idx)).astype(np.int64)
    cuts[-1] = len(idx)
    owner = np.empty(len(idx), dtype=np.int8)
    start = 0
    for k, end in enumerate(cuts):
        owner[start:end] = k
        start = max(start, end)
    return idx, owner


def partition_by_type(types: np.ndarray, strata: np.ndarray, n_clients: int, alpha: float | None, rng: np.random.Generator,
                      train_mask: np.ndarray | None = None, min_train: int = 0, max_attempts: int = 1000) -> tuple[np.ndarray, np.ndarray, int]:
    """Distributes sessions to clients by type.

    alpha=None  → IID: the sessions of every type are distributed to clients in equal shares.
    alpha=α     → for every type the shares are drawn from Dir(α·1_K) (heterogeneity grows as α decreases).
    Every stratum in ``strata`` (e.g. split × label) is distributed separately with the same shares.
    If ``train_mask`` and ``min_train`` are given, shares are redrawn until every client has at least
    ``min_train`` training sessions. Returns: (client numbers, share matrix [type × client],
    number of attempts).
    """
    n_types = int(types.max()) + 1
    for attempt in range(1, max_attempts + 1):
        if alpha is None:
            P = np.full((n_types, n_clients), 1.0 / n_clients)
        else:
            P = rng.dirichlet(np.full(n_clients, float(alpha)), size=n_types)
        owner = np.empty(len(types), dtype=np.int8)
        for c in range(n_types):
            for s in np.unique(strata):
                idx = np.flatnonzero((types == c) & (strata == s))
                if len(idx):
                    shuffled, own = _deal(idx, P[c], rng)
                    owner[shuffled] = own
        if train_mask is None or min_train <= 0:
            return owner, P, attempt
        if np.bincount(owner[train_mask], minlength=n_clients).min() >= min_train:
            return owner, P, attempt
    raise RuntimeError(f"{max_attempts} attempts found no partition with at least {min_train} training sessions per client")


def client_type_matrix(owner: np.ndarray, types: np.ndarray, n_clients: int, n_types: int) -> np.ndarray:
    """Client × type session counts."""
    M = np.zeros((n_clients, n_types), dtype=np.int64)
    np.add.at(M, (owner, types), 1)
    return M


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen–Shannon divergence (bits; 0 = identical distributions, 1 = fully disjoint)."""
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    def kl(a, b):
        nz = a > 0
        return float((a[nz] * np.log2(a[nz] / b[nz])).sum())
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def client_event_counts(store: SessionStore, sessions: np.ndarray, owner_of_session: np.ndarray, n_clients: int, vocab_size: int) -> np.ndarray:
    """Client × event counts (over the lines of the given sessions)."""
    sessions = np.asarray(sessions, dtype=np.int64)
    L = store.lengths[sessions]
    first = np.concatenate(([0], np.cumsum(L)[:-1]))
    idx = np.repeat(store.offsets[sessions] - first, L) + np.arange(int(L.sum()))
    M = np.zeros((n_clients, vocab_size), dtype=np.int64)
    np.add.at(M, (np.repeat(owner_of_session, L), store.events[idx]), 1)
    return M


def client_transition_counts(store: SessionStore, sessions: np.ndarray, owner_of_session: np.ndarray, n_clients: int, vocab_size: int) -> np.ndarray:
    """Client × (previous event, next event) transition counts; transitions do not cross session boundaries.

    Next-event prediction learns transitions, so the heterogeneity measure closest to the task is the
    difference between transition distributions.
    """
    sessions = np.asarray(sessions, dtype=np.int64)
    L = store.lengths[sessions]
    n_pairs = np.maximum(L - 1, 0)
    first = np.concatenate(([0], np.cumsum(n_pairs)[:-1]))
    idx = np.repeat(store.offsets[sessions] - first, n_pairs) + np.arange(int(n_pairs.sum()))
    pair = store.events[idx].astype(np.int64) * vocab_size + store.events[idx + 1]
    M = np.zeros((n_clients, vocab_size * vocab_size), dtype=np.int64)
    np.add.at(M, (np.repeat(owner_of_session, n_pairs), pair), 1)
    return M
