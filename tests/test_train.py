import numpy as np
import torch

from fllog.model import LogLSTM
from fllog.parsing import PAD_ID
from fllog.train import best_g, best_tau, bucket_batches, evaluate, metrics_at, metrics_tau, train_model
from fllog.windows import SessionStore, WindowSet


def make_store(n_normal=300, n_anom=40, seed=0):
    """Normal sessions follow the cycle 2,3,4,5; anomalous ones contain event 9 somewhere."""
    rng = np.random.default_rng(seed)
    seqs, labels = [], []
    for _ in range(n_normal):
        L = int(rng.integers(3, 30)); s0 = int(rng.integers(0, 4))
        seqs.append([2 + (s0 + i) % 4 for i in range(L)]); labels.append(0)
    for _ in range(n_anom):
        L = int(rng.integers(3, 30)); s0 = int(rng.integers(0, 4))
        s = [2 + (s0 + i) % 4 for i in range(L)]; s[int(rng.integers(1, L))] = 9
        seqs.append(s); labels.append(1)
    lens = [len(s) for s in seqs]
    return SessionStore(np.array([e for s in seqs for e in s], dtype=np.int32), np.concatenate(([0], np.cumsum(lens))).astype(np.int64),
                        np.array(labels, dtype=np.int8), np.array(["train"] * len(seqs), dtype=object))


def test_bucketed_batches_have_equal_context_length_and_every_sample_once():
    st = make_store()
    ws = WindowSet(st, np.arange(len(st)), 10, "masked")
    batches = bucket_batches(ws, 64, np.random.default_rng(0))
    c = ws.context_lengths
    assert all(len(set(c[b])) == 1 for b in batches)
    assert sorted(np.concatenate(batches).tolist()) == list(range(len(ws)))


def test_bucketed_processing_matches_pad_and_mask():
    torch.manual_seed(0)
    st = make_store()
    ws = WindowSet(st, np.arange(len(st)), 10, "masked")
    m = LogLSTM(12, 8, 16, mode="masked").eval()
    idx = np.random.default_rng(1).choice(len(ws), 200, replace=False)           # batch of mixed lengths → pack_padded path
    x, l, y, _ = ws.batch(idx)
    mixed = m(torch.from_numpy(x), torch.from_numpy(l))
    for k in np.unique(l):                                                        # batch of equal lengths → path without PAD
        sel = l == k
        same = m(torch.from_numpy(x[sel]), torch.from_numpy(l[sel]))
        assert torch.allclose(mixed[torch.from_numpy(sel)], same, atol=1e-5)


def test_model_learns_and_catches_anomaly():
    torch.manual_seed(0)
    st = make_store()
    normal = np.flatnonzero(st.labels == 0)
    train = WindowSet(st, normal[:200], 10, "masked")
    val_n = WindowSet(st, normal[200:], 10, "masked")
    everyone = np.concatenate([normal[200:], np.flatnonzero(st.labels == 1)])
    val = WindowSet(st, np.sort(everyone), 10, "masked")
    labels = st.labels[val.sessions]
    m = LogLSTM(12, 8, 16, dropout=0.0, mode="masked")
    info, log = train_model(m, train, val_n, val, labels, torch.device("cpu"), lr=0.01, batch_size=64, max_samples=40_000, eval_every=8_000,
                            rng=np.random.default_rng(0), g_max=5, log_fn=lambda s: None)
    assert log.val_loss[-1] < log.val_loss[0] and info["best_val_loss"] < 0.1 and info["best_val_f1_tau"] > 0.95
    ev = evaluate(m, val, torch.device("cpu"))
    g, met = best_g(ev["maxrank_alarm"], labels, 5)
    assert met["f1"] > 0.95 and g == 1                    # the cycle is fully predictable: one candidate is enough
    assert metrics_at(ev["maxrank_alarm"], labels, 12)["recall"] == 0.0   # nothing is anomalous if g is as large as the vocabulary


def test_pad_embedding_trained_only_in_padding_inclusive_model():
    st = make_store()
    for mode in ("masked", "padding_included"):
        torch.manual_seed(0)
        ws = WindowSet(st, np.flatnonzero(st.labels == 0), 10, mode)
        m = LogLSTM(12, 8, 16, dropout=0.0, mode=mode)
        before = m.embedding.weight[PAD_ID].detach().clone()
        opt = torch.optim.SGD(m.parameters(), lr=0.1)
        for idx in bucket_batches(ws, 64, np.random.default_rng(0))[:30]:
            x, l, y, _ = ws.batch(idx)
            from fllog.protocol import loss_fn
            loss = loss_fn(m(torch.from_numpy(x), torch.from_numpy(l)), torch.from_numpy(y), mode)
            opt.zero_grad(); loss.backward(); opt.step()
        changed = not torch.equal(before, m.embedding.weight[PAD_ID].detach())
        assert changed == (mode == "padding_included")
        if mode == "masked":
            assert torch.all(before == 0)                 # the PAD embedding is zero and stays zero


def test_probability_threshold_rule_finds_best_threshold_exactly():
    score = np.array([0.1, 0.2, 5.0, 0.3, 6.0, 4.0, -np.inf, 0.15])
    labels = np.array([0, 0, 1, 0, 1, 0, 1, 0])
    tau, m = best_tau(score, labels)
    assert tau == 5.0 and (m["tp"], m["fp"], m["fn"]) == (2, 0, 1)         # an unscored anomalous session cannot be caught
    assert metrics_tau(score, labels, 4.0)["fp"] == 1
    # equal scores are flagged together: the threshold cannot pass between two equal scores
    tau2, m2 = best_tau(np.array([1.0, 1.0, 0.0]), np.array([1, 0, 0]))
    assert tau2 == 1.0 and (m2["tp"], m2["fp"]) == (1, 1)
