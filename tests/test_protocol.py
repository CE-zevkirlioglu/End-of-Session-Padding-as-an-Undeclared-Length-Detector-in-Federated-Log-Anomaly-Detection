import numpy as np
import torch
from torch import nn

from fllog.parsing import PAD_ID, UNK_ID
from fllog.protocol import (
    binary_metrics, encode_masked, encode_with_padding, flag_samples, left_to_right_padded, loss_fn, session_predictions,
)


def model(vocab=12, emb=8, hid=16):
    torch.manual_seed(0)
    return nn.Embedding(vocab, emb, padding_idx=PAD_ID), nn.LSTM(emb, hid, num_layers=2, batch_first=True)


def test_left_to_right_conversion():
    x = torch.tensor([[0, 0, 5, 6], [2, 3, 4, 5], [0, 0, 0, 9]])
    out = left_to_right_padded(x, torch.tensor([2, 4, 1]))
    assert out.tolist() == [[5, 6, 0, 0], [2, 3, 4, 5], [9, 0, 0, 0]]


def test_pad_does_not_enter_model_in_masked_encoding():
    emb, lstm = model()
    x = torch.tensor([[0, 0, 0, 5, 6, 7], [2, 3, 4, 5, 6, 7], [0, 0, 0, 0, 0, 9]])
    lengths = torch.tensor([3, 6, 1])
    h = encode_masked(emb, lstm, x, lengths)
    # the padded batch result equals giving every sequence alone (without PAD)
    for i, seq in enumerate([[5, 6, 7], [2, 3, 4, 5, 6, 7], [9]]):
        _, (hn, _) = lstm(emb(torch.tensor([seq])))
        assert torch.allclose(h[i], hn[-1, 0], atol=1e-6)


def test_pad_changes_result_in_padding_inclusive_encoding():
    emb, lstm = model()
    emb_tok = nn.Embedding(12, 8)                         # PAD as an ordinary symbol: trainable embedding
    x = torch.tensor([[0, 0, 0, 5, 6, 7]])
    masked = encode_masked(emb, lstm, x, torch.tensor([3]))
    padded = encode_with_padding(emb_tok, lstm, x)
    assert not torch.allclose(masked, padded, atol=1e-4)


def test_pad_target_gives_zero_loss_and_zero_gradient_in_masked_loss():
    logits = torch.randn(4, 12, requires_grad=True)
    y = torch.tensor([5, PAD_ID, 7, PAD_ID])
    loss = loss_fn(logits, y, "masked")
    loss.backward()
    assert torch.all(logits.grad[1] == 0) and torch.all(logits.grad[3] == 0)
    assert torch.any(logits.grad[0] != 0)
    only_real = loss_fn(logits[[0, 2]].detach(), y[[0, 2]], "masked")
    assert torch.isclose(loss.detach(), only_real)
    # under the padding-inclusive protocol the PAD target enters the loss
    assert not torch.isclose(loss_fn(logits.detach(), y, "padding_included"), only_real)


def scores(*tops, vocab=8):
    """The given classes get the highest score in every row (in order)."""
    out = torch.full((len(tops), vocab), -5.0)
    for i, t in enumerate(tops):
        for r, c in enumerate(t):
            out[i, c] = 10.0 - r
    return out


def test_decision_rule_top_g():
    lg = scores([3, 4, 5], [3, 4, 5], [3, 4, 5])
    y = torch.tensor([4, 6, 5])
    flagged, scored = flag_samples(lg, y, top_g=2, mode="masked")
    assert flagged.tolist() == [False, True, True] and scored.tolist() == [True, True, True]
    flagged, _ = flag_samples(lg, y, top_g=3, mode="masked")
    assert flagged.tolist() == [False, True, False]


def test_pad_candidate_only_under_padding_inclusive_protocol():
    lg = scores([PAD_ID, 3], [PAD_ID, 3])                 # the model expects PAD most
    y = torch.tensor([3, PAD_ID])
    f_m, s_m = flag_samples(lg, y, top_g=1, mode="masked")
    assert f_m.tolist() == [False, False] and s_m.tolist() == [True, False]   # PAD is removed → 3 is the first candidate; the PAD target is not counted
    f_p, s_p = flag_samples(lg, y, top_g=1, mode="padding_included")
    assert f_p.tolist() == [True, False] and s_p.tolist() == [True, True]     # PAD is the first candidate; PAD→PAD counts as correct


def test_unk_policy():
    lg = scores([UNK_ID, 3], [3, 4])
    y = torch.tensor([UNK_ID, UNK_ID])
    f, s = flag_samples(lg, y, top_g=2, mode="masked", unk_policy="alarm")
    assert f.tolist() == [True, True] and s.tolist() == [True, True]          # UNK cannot be a candidate even with the highest score
    f, s = flag_samples(lg, y, top_g=2, mode="masked", unk_policy="mask")
    assert f.tolist() == [False, False] and s.tolist() == [False, False]      # excluded from the decision


def test_session_decision_and_metrics():
    flagged = np.array([0, 0, 1, 0, 0, 0], dtype=bool)
    scored = np.array([1, 1, 1, 1, 0, 0], dtype=bool)
    sid = np.array([0, 0, 1, 2, 3, 3])
    pred, n_scored = session_predictions(flagged, scored, sid, n_sessions=5)
    assert pred.tolist() == [False, True, False, False, False]
    assert n_scored.tolist() == [2, 1, 1, 0, 0]           # sessions 3 and 4 could not be scored → count as normal
    m = binary_metrics(pred, np.array([0, 1, 1, 0, 1]))
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 0, 2, 2)
    assert m["precision"] == 1.0 and abs(m["recall"] - 1 / 3) < 1e-12 and m["fpr"] == 0.0
    assert abs(m["f1"] - 0.5) < 1e-12


def test_sfl_equals_cross_entropy_at_gamma_zero_and_suppresses_easy_samples():
    import numpy as np
    import torch

    from fllog.protocol import focal_loss, inverse_frequency_alpha, loss_fn

    torch.manual_seed(0)
    logits = torch.randn(64, 9); y = torch.randint(0, 9, (64,))
    for mode in ("masked", "padding_included"):
        assert torch.allclose(focal_loss(logits, y, mode, gamma=0.0), loss_fn(logits, y, mode), atol=1e-6)
    # an easy sample (p ≈ 1) gives almost zero loss with γ > 0; a hard sample is kept
    easy = torch.tensor([[10.0, 0.0, 0.0]]); hard = torch.tensor([[0.0, 0.0, 0.0]]); t = torch.tensor([1])
    e0, e2 = focal_loss(torch.roll(easy, 1, 1), t, "masked", 0.0), focal_loss(torch.roll(easy, 1, 1), t, "masked", 2.0)
    h0, h2 = focal_loss(hard, t, "masked", 0.0), focal_loss(hard, t, "masked", 2.0)
    assert e2 / e0 < 1e-6 and 0.3 < h2 / h0 < 0.6
    # the PAD target does not enter the loss under the masked protocol
    yp = y.clone(); yp[:10] = 0
    assert torch.allclose(focal_loss(logits, yp, "masked", 2.0), focal_loss(logits[10:], yp[10:], "masked", 2.0), atol=1e-6)
    # inverse frequency weights: the rare class is heavier, the sample-weighted mean is 1, the upper bound is 10
    targets = np.array([2] * 900 + [3] * 90 + [4] * 10)
    a = inverse_frequency_alpha(targets, 6, power=0.5, clip=10.0).numpy()
    assert a[4] > a[3] > a[2] and a[0] == 1.0 and a[5] == 1.0 and a.max() <= 10.0
    assert abs((900 * a[2] + 90 * a[3] + 10 * a[4]) / 1000 - 1.0) < 1e-5
    assert inverse_frequency_alpha(np.array([2] * 100000 + [3]), 5, power=1.0, clip=10.0).numpy()[3] == 10.0


def test_dasi_negatives_avoid_target_and_seen_transitions():
    import numpy as np
    import torch

    from fllog.protocol import dasi_candidates, dasi_loss

    V = 8
    # windows: last event 2 → target 3 or 4; last event 3 → target 2; event 5 occurs only in the context; 6 and 7 never occur locally
    x = np.array([[0, 0, 5, 2], [0, 5, 2, 2], [0, 0, 2, 3], [5, 2, 3, 3]])
    y = np.array([3, 4, 2, 2])
    cand = dasi_candidates(x, y, V)
    assert cand[2].tolist() == [0, 0, 1, 0, 0, 1, 0, 0]          # 3 and 4 were seen after 2; 2 and 5 were not; 6 and 7 are absent locally; PAD/UNK never
    assert cand[3].tolist() == [0, 0, 0, 1, 1, 1, 0, 0]
    assert cand[0].sum() == 0 and cand[1].sum() == 0 and cand[:, 6].sum() == 0 and cand[:, 0].sum() == 0 and cand[:, 1].sum() == 0
    xt, yt = torch.tensor(x), torch.tensor(y)
    torch.manual_seed(0)
    logits = torch.randn(4, V, requires_grad=True)
    g = torch.Generator().manual_seed(0)
    for _ in range(20):
        loss, neg = dasi_loss(logits, xt, yt, cand, k=2, generator=g)
        for b in range(4):
            for n in neg[b].tolist():
                if n >= 0:
                    assert n != y[b] and cand[x[b, -1], n] == 1 and n > 1
    # the loss lowers the probability of the negatives
    loss, neg = dasi_loss(logits, xt, yt, cand, k=2, generator=torch.Generator().manual_seed(1))
    loss.backward()
    assert loss.item() > 0 and all(logits.grad[b, n] > 0 for b in range(4) for n in neg[b].tolist() if n >= 0)
    # the loss is zero when there is no candidate
    z, neg0 = dasi_loss(torch.randn(2, V), torch.tensor([[0, 0, 0, 1], [0, 0, 0, 1]]), torch.tensor([2, 3]), cand, k=2)
    assert z.item() == 0.0 and (neg0 == -1).all()
