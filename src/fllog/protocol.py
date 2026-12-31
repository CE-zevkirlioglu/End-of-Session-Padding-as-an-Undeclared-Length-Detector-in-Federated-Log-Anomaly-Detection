"""Evaluation protocols: masking, decision rule and session-level metrics.

Decision rule (DeepLog): a sample is anomalous if its true target is not among the g most likely
candidates of the model; a session with at least one anomalous sample is anomalous.

Protocol differences
  masked            PAD can be neither a candidate nor a target. Single-event sessions cannot be
                    scored and count as normal (their number is reported).
  padding_included  PAD is an ordinary class: it can be a candidate and a target.

Target policy for UNK (an event unseen in training)
  alarm   a sample with UNK target counts directly as anomalous (unseen event = anomaly).
  mask    a sample with UNK target is excluded from the decision (against concept drift; BGL).
UNK can never be a candidate under either policy: it is never seen as a target in training, so its
probability is meaningless.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from .parsing import PAD_ID, UNK_ID

UNK_POLICIES = ("alarm", "mask")


def left_to_right_padded(x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Converts a left-padded sequence [PAD … PAD e1 … ek] into a right-padded one [e1 … ek PAD … PAD].

    pack_padded_sequence needs the real events first.
    """
    B, W = x.shape
    shift = (W - lengths).unsqueeze(1)
    idx = (torch.arange(W, device=x.device).unsqueeze(0) + shift) % W
    out = torch.gather(x, 1, idx)
    keep = torch.arange(W, device=x.device).unsqueeze(0) < lengths.unsqueeze(1)
    return torch.where(keep, out, torch.full_like(out, PAD_ID))


def encode_masked(embedding: nn.Embedding, lstm: nn.LSTM, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Masked encoding: PAD positions never enter the LSTM. Returns the hidden state at the last real event."""
    xr = left_to_right_padded(x, lengths)
    packed = pack_padded_sequence(embedding(xr), lengths.cpu(), batch_first=True, enforce_sorted=False)
    _, (h_n, _) = lstm(packed)
    return h_n[-1]


def encode_with_padding(embedding: nn.Embedding, lstm: nn.LSTM, x: torch.Tensor) -> torch.Tensor:
    """Padding-inclusive encoding: PAD enters the LSTM as an ordinary symbol. Returns the output of the last step."""
    out, _ = lstm(embedding(x))
    return out[:, -1]


def loss_fn(logits: torch.Tensor, y: torch.Tensor, mode: str, weight: torch.Tensor | None = None) -> torch.Tensor:
    """Cross entropy. Under the masked protocol positions with PAD target do not enter the loss."""
    if mode == "masked":
        return F.cross_entropy(logits, y, ignore_index=PAD_ID, weight=weight)
    return F.cross_entropy(logits, y, weight=weight)


def focal_loss(logits: torch.Tensor, y: torch.Tensor, mode: str, gamma: float = 2.0, alpha: torch.Tensor | None = None) -> torch.Tensor:
    """Sequence Focal Loss (SFL): L = −α_y · (1 − p_y)^γ · log p_y, averaged over samples.

    The share of easy samples (predicted correctly with high probability) in the loss shrinks by (1 − p)^γ; rare
    targets can be weighted by α_y. With γ = 0 and α = None it equals cross entropy.
    Under the masked protocol positions with PAD target do not enter the loss.
    """
    logp = F.log_softmax(logits, dim=1)
    lp = logp.gather(1, y.unsqueeze(1)).squeeze(1)
    w = (1.0 - lp.exp()).clamp_min(0.0).pow(gamma) if gamma > 0 else torch.ones_like(lp)
    if alpha is not None:
        w = w * alpha[y]
    loss = -w * lp
    if mode == "masked":
        keep = y != PAD_ID
        return loss[keep].sum() / keep.sum().clamp_min(1)
    return loss.mean()


def inverse_frequency_alpha(targets, vocab_size: int, power: float = 0.5, clip: float = 10.0) -> torch.Tensor:
    """SFL class weights: α_c ∝ (local frequency_c)^(−power), scaled so that the sample-weighted mean is 1 and
    then clipped from above with ``clip``. Classes never seen locally get weight 1."""
    import numpy as np

    cnt = np.bincount(np.asarray(targets), minlength=vocab_size).astype(np.float64)
    seen = cnt > 0
    a = np.ones(vocab_size, dtype=np.float64)
    a[seen] = cnt[seen] ** (-power)
    a[seen] *= cnt[seen].sum() / (cnt[seen] * a[seen]).sum()          # Σ n_c·α_c / Σ n_c = 1
    return torch.tensor(np.minimum(a, clip), dtype=torch.float32)


def dasi_candidates(x, y, vocab_size: int) -> torch.Tensor:
    """DASI candidate matrix (V × V, 0/1): row = last seen event, column = an event not expected after that event.

    To be a candidate an event must (i) be in the local vocabulary of the client (seen at least once in local training
    data), (ii) NEVER have been seen after that last event in local training data, and (iii) be neither PAD nor UNK.
    x: windows (N × W, left-padded; the last column is the most recent event), y: targets.
    """
    import numpy as np

    x, y = np.asarray(x), np.asarray(y)
    prev = x[:, -1]
    seen = np.zeros((vocab_size, vocab_size), dtype=bool)
    seen[prev, y] = True
    local = np.zeros(vocab_size, dtype=bool)
    local[np.unique(y)] = True
    local[np.unique(x)] = True
    local[[PAD_ID, UNK_ID]] = False
    cand = (~seen) & local[None, :]
    cand[[PAD_ID, UNK_ID], :] = False
    return torch.tensor(cand, dtype=torch.float32)


def dasi_loss(logits: torch.Tensor, x: torch.Tensor, y: torch.Tensor, cand: torch.Tensor, k: int = 4, generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """DASI unlikelihood loss: L = −mean log(1 − p(n | context)), n = sampled synthetic negative events.

    For every sample at most ``k`` negatives are sampled among the events never seen locally after the last event
    (the true target is never selected as a negative). Returns: (loss, selected negatives B × k; −1 where there is no candidate).
    """
    prev = x[:, -1]
    w = cand[prev].clone()                                   # B × V
    w.scatter_(1, y.unsqueeze(1), 0.0)                       # the true target cannot be a negative
    n_cand = w.sum(dim=1)
    valid = n_cand > 0
    neg = torch.full((x.shape[0], k), -1, dtype=torch.long, device=x.device)
    if not bool(valid.any()):
        return logits.sum() * 0.0, neg
    wv = w[valid]
    kk = int(min(k, int(n_cand[valid].min().item())))        # safe k for sampling without replacement
    idx = torch.multinomial(wv.cpu(), kk, replacement=False, generator=generator).to(x.device)
    neg[valid, :kk] = idx
    p = torch.softmax(logits[valid].float(), dim=1).gather(1, idx)
    loss = -torch.log1p(-p.clamp(max=1.0 - 1e-6)).mean()
    return loss, neg


def flag_samples(logits: torch.Tensor, y: torch.Tensor, top_g: int, mode: str, unk_policy: str = "alarm") -> tuple[torch.Tensor, torch.Tensor]:
    """Sample-level decision. Returns: (is anomalous, took part in the decision)."""
    if unk_policy not in UNK_POLICIES:
        raise ValueError(f"unk_policy must be one of {UNK_POLICIES}")
    scores = logits.detach().clone()
    scores[:, UNK_ID] = float("-inf")                 # UNK cannot be a candidate
    if mode == "masked":
        scores[:, PAD_ID] = float("-inf")             # PAD cannot be a candidate
    g = min(top_g, scores.shape[1])
    top = scores.topk(g, dim=1).indices
    miss = ~(top == y.unsqueeze(1)).any(dim=1)
    scored = torch.ones_like(miss)
    if mode == "masked":
        scored &= y != PAD_ID
    is_unk = y == UNK_ID
    if unk_policy == "alarm":
        miss = miss | is_unk
    else:
        scored &= ~is_unk
    return miss & scored, scored


def session_predictions(flagged: np.ndarray, scored: np.ndarray, sid: np.ndarray, n_sessions: int) -> tuple[np.ndarray, np.ndarray]:
    """Session-level decision: at least one anomalous sample → anomalous. Returns: (prediction, number of scored samples)."""
    n_flag = np.bincount(sid, weights=flagged.astype(np.float64), minlength=n_sessions)
    n_scored = np.bincount(sid, weights=scored.astype(np.float64), minlength=n_sessions)
    return n_flag > 0, n_scored.astype(np.int64)


def binary_metrics(pred: np.ndarray, label: np.ndarray) -> dict:
    """Session-level precision, recall, F1, FPR and confusion matrix."""
    pred, label = np.asarray(pred, dtype=bool), np.asarray(label, dtype=bool)
    tp = int((pred & label).sum()); fp = int((pred & ~label).sum())
    fn = int((~pred & label).sum()); tn = int((~pred & ~label).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall, "f1": f1, "fpr": fpr}
