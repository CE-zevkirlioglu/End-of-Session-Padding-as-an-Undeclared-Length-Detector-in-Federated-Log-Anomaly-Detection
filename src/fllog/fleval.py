"""Evaluation of federated runs: scenario data, client view, decision rule.

Client view: every session is scored with the model used by the client that owns it (the global model
in FedAvg, the own model of the client in local-only training, global body + local head in partial
sharing). The decision threshold is selected in two schemes:

  shared   one rule and threshold, selected on the pooled validation sessions of all clients
           (computable when clients share only confusion counts)
  client   every client selects its rule and threshold on its own validation data (no extra communication)
"""

from __future__ import annotations

import json
from typing import Callable

import numpy as np

from .paths import PROCESSED_DIR
from .protocol import binary_metrics
from .train import EvalCache, best_g, best_tau, evaluate_cached
from .windows import SessionStore

KEYS = ("maxrank_alarm", "score_alarm", "maxrank_mask", "score_mask")


def load_scenario(dataset: str, scenario: str, seed: int) -> tuple[SessionStore, np.ndarray, int, dict]:
    """Sessions of one scenario encoded with the federated vocabulary, the client assignment and the vocabulary size."""
    import pyarrow.parquet as pq

    base = PROCESSED_DIR / dataset
    name = "natural" if scenario == "natural" else f"{scenario}_s{seed}"
    fed = pq.read_table(base / "federated" / f"{name}.parquet", columns=["session_id", "client", "events"])
    ref = pq.read_table(base / "sessions" / "sessions.parquet", columns=["session_id", "label", "split"])
    assert fed["session_id"].equals(ref["session_id"]), "The federated file and the session file must be in the same order"
    ev = fed["events"].combine_chunks()
    store = SessionStore(events=ev.values.to_numpy().astype(np.int32, copy=False), offsets=ev.offsets.to_numpy().astype(np.int64),
                         labels=ref["label"].to_numpy().astype(np.int8), splits=np.asarray(ref["split"].to_pylist(), dtype=object))
    info = json.load(open(base / "federated" / f"{name}_vocab.json", encoding="utf-8"))
    return store, fed["client"].to_numpy().astype(np.int64), int(info["vocab_size"]), {k: v for k, v in info.items() if k != "digest_id"}


def score_view(model, cache: EvalCache, owner: np.ndarray, device, mode: str, load_client: Callable[[int], None] | None) -> dict[str, np.ndarray]:
    """Scores sessions in the client view. Without ``load_client`` the model is used as it is (global).

    ``owner``: the client that owns each session in the cache.
    """
    if load_client is None:
        ev = evaluate_cached(model, cache, device, eval_mode=mode)
        return {k: ev[k] for k in KEYS}
    n = len(owner)
    out = {k: np.full(n, -1, dtype=np.int64) if k.startswith("maxrank") else np.full(n, -np.inf) for k in KEYS}
    for k in np.unique(owner):
        m = owner == k
        load_client(int(k))
        ev = evaluate_cached(model, cache, device, eval_mode=mode, session_mask=m)
        for key in KEYS:
            out[key][m] = ev[key]
    return out


def fit_rule(maxrank: np.ndarray, score: np.ndarray, labels: np.ndarray, g_max: int) -> tuple[str, float]:
    """Selects the rule and threshold with the higher validation F1 (probability threshold τ on ties).

    If validation has no anomalous session, the threshold is set just above the highest normal score
    (zero false alarms on validation).
    """
    y = labels == 1
    if not y.any():
        finite = score[np.isfinite(score)]
        return "tau", float(np.nextafter(finite.max(), np.inf)) if len(finite) else float("inf")
    g, mg = best_g(maxrank, labels, g_max)
    tau, mt = best_tau(score, labels)
    return ("tau", tau) if mt["f1"] >= mg["f1"] else ("topg", float(g))


def apply_rule(rule: tuple[str, float], maxrank: np.ndarray, score: np.ndarray) -> np.ndarray:
    kind, thr = rule
    return score >= thr if kind == "tau" else maxrank >= thr


def _sum_metrics(parts: list[dict]) -> dict:
    tp, fp, fn, tn = (sum(p[k] for p in parts) for k in ("tp", "fp", "fn", "tn"))
    pred = np.r_[np.ones(tp + fp, bool), np.zeros(fn + tn, bool)]
    lab = np.r_[np.ones(tp, bool), np.zeros(fp, bool), np.ones(fn, bool), np.zeros(tn, bool)]
    return binary_metrics(pred, lab)


def client_summary(per_client: list[dict]) -> dict:
    """Summary of client F1 values. F1 is undefined for a client without test anomalies and is left out of the summary."""
    f1 = np.array([p["f1"] for p in per_client if p["tp"] + p["fn"] > 0])
    return {"n_measured": int(len(f1)), "n_without_anomaly": int(len(per_client) - len(f1)),
            "mean": float(f1.mean()) if len(f1) else float("nan"), "std": float(f1.std(ddof=0)) if len(f1) else float("nan"),
            "worst": float(f1.min()) if len(f1) else float("nan"), "best": float(f1.max()) if len(f1) else float("nan")}


def decide(views: dict[str, dict[str, np.ndarray]], labels: dict[str, np.ndarray], owners: dict[str, np.ndarray], n_clients: int,
           g_max: int, policy: str = "alarm", val: str = "validation") -> dict:
    """Results of one evaluation point under the two threshold schemes (pooled and per client)."""
    mr = {s: v[f"maxrank_{policy}"] for s, v in views.items()}
    sc = {s: v[f"score_{policy}"] for s, v in views.items()}
    out = {}
    shared = fit_rule(mr[val], sc[val], labels[val], g_max)
    own = []
    for k in range(n_clients):
        m = owners[val] == k
        own.append(fit_rule(mr[val][m], sc[val][m], labels[val][m], g_max) if m.any() else shared)
    for name in ("shared", "client"):
        res = {"rule": list(shared) if name == "shared" else [list(r) for r in own], "split": {}}
        for s in views:
            per = []
            for k in range(n_clients):
                m = owners[s] == k
                rule = shared if name == "shared" else own[k]
                per.append(binary_metrics(apply_rule(rule, mr[s][m], sc[s][m]), labels[s][m] == 1))
            res["split"][s] = {"pooled": _sum_metrics(per), "client": per, "summary": client_summary(per)}
        out[name] = res
    return out
