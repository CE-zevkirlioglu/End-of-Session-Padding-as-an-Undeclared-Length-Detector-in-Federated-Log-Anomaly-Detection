"""Training and evaluation loops (centralized training; the client side of federated training uses them too).

Batches are bucketed by context length: all samples of a batch have the same number of real predecessors.
Under the masked protocol this lets the model run directly without producing any PAD (exactly the same
result as pad + mask, 2–6 times faster). The padding-inclusive protocol uses the same bucketing; the only
differences are that PAD enters the model and the end-of-session samples.

Evaluation stores the worst rank of every session (the highest rank of the true target among the
candidates), so the Top-g decision is computed for every g without running the model again.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from .parsing import PAD_ID, UNK_ID
from .protocol import binary_metrics, loss_fn
from .windows import SessionStore, WindowSet

BIG_RANK = 10_000          # UNK target ("alarm" policy): anomalous for every g


def bucket_batches(ws: WindowSet, batch_size: int, rng: np.random.Generator | None, shuffle: bool = True, subset: np.ndarray | None = None) -> list[np.ndarray]:
    """Buckets samples by context length and splits them into batches; the batch order is shuffled.

    If ``subset`` is given only those sample indices are used (e.g. the local training budget of one round).
    """
    c = ws.context_lengths if subset is None else ws.context_lengths[subset]
    batches = []
    for k in np.unique(c):
        idx = np.flatnonzero(c == k) if subset is None else subset[c == k]
        if shuffle:
            rng.shuffle(idx)
        batches.extend(idx[i:i + batch_size] for i in range(0, len(idx), batch_size))
    if shuffle:
        order = rng.permutation(len(batches))
        batches = [batches[i] for i in order]
    return batches


def to_device(arrs, device):
    return [torch.from_numpy(a).to(device) for a in arrs]


def free_cache(device) -> None:
    """Apple MPS does not release the memory of large temporary tensors by itself; it is emptied by hand."""
    if getattr(device, "type", str(device)) == "mps":
        torch.mps.empty_cache()


@torch.no_grad()
def _score_batch(model, x, l, y, device, mode):
    """Rank and −log probability of the target for one batch."""
    xt, lt, yt = to_device((x, l, y), device)
    logits = model(xt, lt, mode).float()
    logp = torch.log_softmax(logits, dim=1)
    tgt = logp.gather(1, yt.unsqueeze(1)).squeeze(1)
    scores = logits.clone()
    scores[:, UNK_ID] = float("-inf")
    if mode == "masked":
        scores[:, PAD_ID] = float("-inf")
    true_score = scores.gather(1, yt.unsqueeze(1))
    r = (scores > true_score).sum(dim=1)
    return r.cpu().numpy(), (-tgt).cpu().numpy()


def _aggregate(rank: np.ndarray, nll: np.ndarray, y_all: np.ndarray, pos: np.ndarray, S: int) -> dict:
    """Session-level summaries from sample-level ranks and −log probabilities (pos: sample → session position)."""
    n = len(rank)
    is_unk = y_all == UNK_ID
    def session_max(values, mask):
        out = np.full(S, -1, dtype=np.int64)
        np.maximum.at(out, pos[mask], values[mask])
        return out
    all_true = np.ones(n, dtype=bool)
    rank_alarm = np.where(is_unk, BIG_RANK, rank).astype(np.int64)
    score = np.full(S, -np.inf, dtype=np.float64)
    np.maximum.at(score, pos, np.where(is_unk, 1e3, nll).astype(np.float64))
    score_mask = np.full(S, -np.inf, dtype=np.float64)
    np.maximum.at(score_mask, pos[~is_unk], nll[~is_unk].astype(np.float64))
    return {
        "maxrank_alarm": session_max(rank_alarm, all_true),      # −1: no scored sample → counts as normal
        "maxrank_mask": session_max(rank.astype(np.int64), ~is_unk),
        "score_alarm": score, "score_mask": score_mask,
        "n_scored_alarm": np.bincount(pos, minlength=S), "n_scored_mask": np.bincount(pos[~is_unk], minlength=S),
        "nll": float(nll[~is_unk].astype(np.float64).sum() / max(int((~is_unk).sum()), 1)), "n_samples": n,
        "top1_acc": float(((rank == 0) & ~is_unk).sum() / max((~is_unk).sum(), 1)),
    }


def evaluate(model, ws: WindowSet, device, eval_mode: str | None = None, batch_size: int = 8192) -> dict:
    """Scores a sample set. The returned dictionary holds session-level summaries (in ws.sessions order)."""
    mode = eval_mode or model.mode
    assert ws.mode == mode, "The sample set and the evaluation protocol must be the same"
    model.eval()
    n = len(ws)
    rank = np.zeros(n, dtype=np.int32)
    nll = np.zeros(n, dtype=np.float32)
    y_all = np.zeros(n, dtype=np.int64)
    with torch.no_grad():
        for idx in bucket_batches(ws, batch_size, None, shuffle=False):
            x, l, y, _ = ws.batch(idx)
            rank[idx], nll[idx] = _score_batch(model, x, l, y, device, mode)
            y_all[idx] = y
    free_cache(device)
    pos = np.searchsorted(ws.sessions, ws.sid)                 # sample → position in ws.sessions
    return _aggregate(rank, nll, y_all, pos, len(ws.sessions))


class EvalCache:
    """Unique (window, target) rows of a sample set.

    The same window repeats many times in log data (89 times in the HDFS test set, 20 times in BGL). The model
    runs on the unique rows only and the result is spread to all samples. It gives the same result as
    ``evaluate`` and needs 20–90 times fewer model calls.
    """

    def __init__(self, ws: WindowSet):
        self.mode = ws.mode
        x, l, y, sid = ws.batch(np.arange(len(ws)))
        key = np.ascontiguousarray(np.concatenate([x.astype(np.int32), y.astype(np.int32)[:, None]], axis=1))
        void = key.view(np.dtype((np.void, key.dtype.itemsize * key.shape[1]))).ravel()
        _, first, inv = np.unique(void, return_index=True, return_inverse=True)
        self.x, self.l, self.y = x[first], l[first], y[first]
        self.inv = inv.astype(np.int64).ravel()
        self.y_all = np.asarray(y, dtype=np.int64)
        self.sessions = ws.sessions
        self.pos = np.searchsorted(ws.sessions, sid)
        self.n_unique = len(first)

    def batches(self, used: np.ndarray, batch_size: int) -> list[np.ndarray]:
        out = []
        lu = self.l[used]
        for k in np.unique(lu):
            idx = used[lu == k]
            out.extend(idx[i:i + batch_size] for i in range(0, len(idx), batch_size))
        return out


def evaluate_cached(model, cache: EvalCache, device, eval_mode: str | None = None, batch_size: int = 8192, session_mask: np.ndarray | None = None) -> dict:
    """Same output as ``evaluate``; the model runs on the unique rows only.

    If ``session_mask`` is given only those sessions are scored (output in the order of the selected sessions).
    """
    mode = eval_mode or model.mode
    assert cache.mode == mode, "The sample set and the evaluation protocol must be the same"
    model.eval()
    if session_mask is None:
        samp, used, pos, S = slice(None), np.arange(cache.n_unique), cache.pos, len(cache.sessions)
    else:
        samp = session_mask[cache.pos]
        used = np.unique(cache.inv[samp])
        pos, S = (np.cumsum(session_mask) - 1)[cache.pos[samp]], int(session_mask.sum())
    rank_u = np.zeros(cache.n_unique, dtype=np.int32)
    nll_u = np.zeros(cache.n_unique, dtype=np.float32)
    with torch.no_grad():
        for idx in cache.batches(used, batch_size):
            rank_u[idx], nll_u[idx] = _score_batch(model, cache.x[idx], cache.l[idx], cache.y[idx], device, mode)
    free_cache(device)
    inv = cache.inv[samp]
    return _aggregate(rank_u[inv], nll_u[inv], cache.y_all[samp], pos, S)


def metrics_at(maxrank: np.ndarray, labels: np.ndarray, g: int) -> dict:
    """Session-level metrics with the Top-g decision: a session is anomalous if its worst rank ≥ g."""
    return binary_metrics(maxrank >= g, labels == 1)


def best_g(maxrank: np.ndarray, labels: np.ndarray, g_max: int) -> tuple[int, dict]:
    """The g that maximises F1 on the validation set (smaller g on ties)."""
    best = (1, metrics_at(maxrank, labels, 1))
    for g in range(2, g_max + 1):
        m = metrics_at(maxrank, labels, g)
        if m["f1"] > best[1]["f1"] + 1e-12:
            best = (g, m)
    return best


def best_tau(score: np.ndarray, labels: np.ndarray) -> tuple[float, dict]:
    """Probability threshold rule: a session is anomalous if its score (−log probability of the most surprising event) ≥ τ.

    The τ that maximises F1 on the validation set is found exactly (all candidate thresholds are tried).
    Sessions with score −inf (unscored) are not anomalous at any threshold.
    """
    y = labels == 1
    finite = np.isfinite(score)
    order = np.argsort(-np.where(finite, score, -np.inf), kind="stable")
    s_sorted, y_sorted = score[order], y[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(~y_sorted)
    n_pos = int(y.sum())
    f1 = 2 * tp / (tp + fp + n_pos)
    # only the last positions where the score changes are valid thresholds (equal scores are flagged together)
    last = np.r_[s_sorted[1:] != s_sorted[:-1], True] & np.isfinite(s_sorted)
    if not last.any():
        return float("inf"), binary_metrics(np.zeros_like(y), y)
    i = int(np.flatnonzero(last)[np.argmax(f1[last])])
    tau = float(s_sorted[i])
    return tau, binary_metrics(score >= tau, y)


def metrics_tau(score: np.ndarray, labels: np.ndarray, tau: float) -> dict:
    return binary_metrics(score >= tau, labels == 1)


def pr_auc(score: np.ndarray, labels: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score

    s = np.where(np.isfinite(score), score, -1.0)
    return float(average_precision_score(labels == 1, s))


@dataclass
class TrainLog:
    samples: list = field(default_factory=list)
    train_loss: list = field(default_factory=list)
    val_loss: list = field(default_factory=list)
    val_f1_tau: list = field(default_factory=list)
    val_f1_topg: list = field(default_factory=list)
    val_g: list = field(default_factory=list)
    val_tau: list = field(default_factory=list)
    seconds: list = field(default_factory=list)


def train_model(model, train_ws: WindowSet, val_loss_ws: WindowSet, val_ws: WindowSet, val_labels: np.ndarray, device, *, lr: float, batch_size: int,
                max_samples: int, eval_every: int, rng: np.random.Generator, g_max: int, select: str = "val_f1", log_fn=print) -> tuple[dict, TrainLog]:
    """Fixed-budget training; validation runs every ``eval_every`` samples and the best checkpoint is restored.

    select="val_f1"   : the checkpoint with the highest validation F1 (with the better of the two decision rules) (default).
                        Top-g and τ are selected on the labelled validation set anyway, so no extra information is used.
    select="val_loss" : the checkpoint with the lowest validation loss.
    val_loss_ws: normal validation sessions (for the loss) · val_ws: all validation sessions (for F1, g and τ).
    """
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    log = TrainLog()
    seen, since, run_loss, run_n, step = 0, 0, 0.0, 0, 0
    best_key, best_state, best_at = None, None, 0
    t0 = time.time()
    done = False
    while not done:
        for idx in bucket_batches(train_ws, batch_size, rng):
            step += 1
            if step % 500 == 0:
                free_cache(device)
            model.train()
            x, l, y = to_device(train_ws.batch(idx)[:3], device)
            loss = loss_fn(model(x, l), y, model.mode)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            b = len(idx)
            seen += b; since += b; run_loss += float(loss.detach()) * b; run_n += b
            if since >= eval_every or seen >= max_samples:
                vl = evaluate(model, val_loss_ws, device)["nll"]
                ev = evaluate(model, val_ws, device)
                g, mg = best_g(ev["maxrank_alarm"], val_labels, g_max)
                tau, mt = best_tau(ev["score_alarm"], val_labels)
                log.samples.append(seen); log.train_loss.append(run_loss / run_n); log.val_loss.append(vl)
                log.val_f1_tau.append(mt["f1"]); log.val_f1_topg.append(mg["f1"]); log.val_g.append(g); log.val_tau.append(tau); log.seconds.append(time.time() - t0)
                log_fn(f"  {seen / 1e6:6.2f} M samples · training loss {run_loss / run_n:.4f} · validation loss {vl:.4f} · validation F1: threshold {mt['f1']:.4f} (τ={tau:.2f}), "
                       f"top-g {mg['f1']:.4f} (g={g}) · {time.time() - t0:.0f} s")
                since, run_loss, run_n = 0, 0.0, 0
                vf = max(mt["f1"], mg["f1"])                       # validation F1 of the better of the two decision rules
                key = (vf, -vl) if select == "val_f1" else (-vl, vf)
                if best_key is None or key > best_key:
                    best_key, best_at = key, seen
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if seen >= max_samples:
                    done = True
                    break
    model.load_state_dict(best_state)
    return {"selected_at_samples": best_at, "samples_seen": seen, "seconds": time.time() - t0, "select": select,
            "best_val_loss": float(min(log.val_loss)), "best_val_f1_tau": float(max(log.val_f1_tau))}, log
