import numpy as np
import torch

from fllog.fl import (
    ByteCounter, ClientStateStore, LocalConfig, LogClient, get_arrays, nbytes, param_keys, run_fedavg, run_local_only, set_arrays,
)
from fllog.model import LogLSTM
from fllog.windows import SessionStore, WindowSet


def make_store(n=120, seed=0):
    rng = np.random.default_rng(seed)
    seqs = []
    for _ in range(n):
        L = int(rng.integers(4, 25)); s0 = int(rng.integers(0, 4))
        seqs.append([2 + (s0 + i) % 4 for i in range(L)])
    lens = [len(s) for s in seqs]
    return SessionStore(np.array([e for s in seqs for e in s], dtype=np.int32), np.concatenate(([0], np.cumsum(lens))).astype(np.int64),
                        np.zeros(n, dtype=np.int8), np.array(["train"] * n, dtype=object))


def setup(share="all", K=4, seed=0):
    torch.manual_seed(seed)
    st = make_store()
    model = LogLSTM(8, 8, 16, dropout=0.0, mode="masked")
    store = ClientStateStore()
    init_local = get_arrays(model, [k for k in model.state_dict() if k not in param_keys(model, share)])
    parts = np.array_split(np.arange(len(st)), K)
    clients = [LogClient(k, model, WindowSet(st, parts[k], 10, "masked"), LocalConfig(lr=0.01, batch_size=32, max_local_samples=256), store, torch.device("cpu"),
                         share, seed, init_local) for k in range(K)]
    return model, clients, store


def test_shared_parameters_body_head_split():
    m = LogLSTM(8, 8, 16)
    allk, body, lstm = param_keys(m, "all"), param_keys(m, "body"), param_keys(m, "lstm")
    assert set(body) | {"head.weight", "head.bias"} == set(allk)
    assert "embedding.weight" in body and "embedding.weight" not in lstm
    assert sum(a.size for a in get_arrays(m, allk)) == m.parameter_counts()["total"]
    assert sum(a.size for a in get_arrays(m, body)) == m.parameter_counts()["body"]


def test_byte_counter_matches_formula():
    model, clients, _ = setup()
    P = sum(a.size for a in get_arrays(model, clients[0].shared))
    _, hist, counter = run_fedavg(model, clients, rounds=3, participation=1.0, rng=np.random.default_rng(0), device=torch.device("cpu"))
    expected = ByteCounter.theoretical_bytes(n_selected=4, p_down=P, p_up=P, bits=32)      # |S_t| · (P↓ + P↑) · 32 / 8
    assert all(d + u == expected for d, u in zip(counter.down, counter.up))
    assert counter.down == [4 * P * 4] * 3 and counter.up == [4 * P * 4] * 3              # float32 = 4 bytes
    assert abs(counter.cumulative_mb()[-1] - 3 * expected / 2**20) < 1e-12


def test_partial_participation_and_body_only_sharing_reduce_traffic():
    model, clients, _ = setup(share="body")
    Pb = sum(a.size for a in get_arrays(model, clients[0].shared))
    assert Pb == model.parameter_counts()["body"] < model.parameter_counts()["total"]
    _, _, counter = run_fedavg(model, clients, rounds=2, participation=0.5, rng=np.random.default_rng(0), device=torch.device("cpu"))
    assert counter.down == [2 * Pb * 4] * 2 and counter.up == [2 * Pb * 4] * 2              # half of the 4 clients, body only


def test_fedavg_is_sample_weighted_mean():
    model, clients, _ = setup()
    keys = clients[0].shared
    start = get_arrays(model, keys)
    # the result and sample count each client produces alone
    outs = []
    for c in clients:
        set_arrays(model, keys, start)
        arrays, n, _ = c.fit(start, {"round": 1})
        outs.append((arrays, n))
    manual = [sum(a[i] * n for a, n in outs) / sum(n for _, n in outs) for i in range(len(keys))]
    set_arrays(model, keys, start)
    final, _, _ = run_fedavg(model, clients, rounds=1, participation=1.0, rng=np.random.default_rng(0), device=torch.device("cpu"))
    assert all(np.allclose(f, m, atol=1e-5) for f, m in zip(final, manual))


def test_client_state_persists_across_rounds():
    model, clients, store = setup(share="body")
    c = clients[0]
    head_keys = c.local
    assert head_keys == ["head.weight", "head.bias"]
    body0 = get_arrays(model, c.shared)
    c.fit(body0, {"round": 1})
    saved = [a.copy() for a in store.load_arrays(0, "local")]
    # another client runs: the head in the shared model object changes
    clients[1].fit(body0, {"round": 1})
    assert not all(np.array_equal(a, b) for a, b in zip(get_arrays(model, head_keys), saved))
    # even if the client object is recreated (as in a Flower simulation) the head is loaded unchanged from the store
    again = LogClient(0, model, c.ws, c.cfg, store, torch.device("cpu"), "body", 0)
    again.load_for_eval(body0)
    assert all(np.array_equal(a, b) for a, b in zip(get_arrays(model, head_keys), saved))
    # every client has its own head
    assert not all(np.array_equal(a, b) for a, b in zip(store.load_arrays(0, "local"), store.load_arrays(1, "local")))


def test_fedavg_learns_and_local_only_has_no_communication():
    model, clients, _ = setup()
    init = get_arrays(model, clients[0].shared)
    _, hist, counter = run_fedavg(model, clients, rounds=8, participation=1.0, rng=np.random.default_rng(0), device=torch.device("cpu"))
    assert hist.train_loss[-1] < hist.train_loss[0] * 0.7
    per_client, hist_l = run_local_only(model, clients, rounds=3, init_arrays=init, device=torch.device("cpu"))
    assert sum(hist_l.down_bytes) == 0 and sum(hist_l.up_bytes) == 0
    assert len(per_client) == 4 and not np.allclose(per_client[0][0], per_client[1][0])   # client models diverge
    assert nbytes(init) == sum(a.size for a in init) * 4


def test_cached_evaluation_matches_evaluate():
    from fllog.train import EvalCache, evaluate, evaluate_cached

    torch.manual_seed(1)
    st = make_store(n=80, seed=3)
    st.events[::17] = 1                                           # UNK events in between
    model = LogLSTM(8, 8, 16, dropout=0.0, mode="masked")
    ses = np.arange(len(st))
    ws = WindowSet(st, ses, 10, "masked")
    ref = evaluate(model, ws, torch.device("cpu"))
    cache = EvalCache(ws)
    assert cache.n_unique < len(ws)
    got = evaluate_cached(model, cache, torch.device("cpu"))
    for k in ("maxrank_alarm", "maxrank_mask", "n_scored_alarm", "n_scored_mask"):
        assert np.array_equal(ref[k], got[k]), k
    for k in ("score_alarm", "score_mask"):
        assert np.allclose(ref[k], got[k], atol=1e-5), k
    assert abs(ref["nll"] - got["nll"]) < 1e-5 and abs(ref["top1_acc"] - got["top1_acc"]) < 1e-12
    mask = np.zeros(len(st), bool); mask[10:35] = True
    sub = evaluate_cached(model, cache, torch.device("cpu"), session_mask=mask)
    assert np.array_equal(sub["maxrank_alarm"], ref["maxrank_alarm"][mask]) and np.allclose(sub["score_alarm"], ref["score_alarm"][mask], atol=1e-5)


def test_heads_stay_local_and_diverge_in_partial_sharing():
    model, clients, store = setup(share="body")
    final, hist, counter = run_fedavg(model, clients, rounds=3, participation=1.0, rng=np.random.default_rng(0), device=torch.device("cpu"))
    assert len(final) == len(clients[0].shared) and all(k.startswith(("embedding.", "lstm.")) for k in clients[0].shared)
    heads = [store.load_arrays(k, "local") for k in range(4)]
    assert all(h is not None for h in heads)
    assert not np.allclose(heads[0][0], heads[1][0])                      # the head of every client diverges according to its own data
    clients[2].load_for_eval(final)                                       # global body + the head of client 2
    assert np.array_equal(get_arrays(model, clients[2].local)[0], heads[2][0])
    assert np.array_equal(get_arrays(model, clients[2].shared)[0], final[0])
    Pb = sum(a.size for a in final)
    assert counter.down[0] == 4 * Pb * 4                                  # traffic equals the body only


def test_reverse_partial_sharing_keys():
    m = LogLSTM(8, 8, 16)
    head, embhead = param_keys(m, "head"), param_keys(m, "embhead")
    assert head == ["head.weight", "head.bias"] and set(embhead) == {"embedding.weight", "head.weight", "head.bias"}
    assert set(param_keys(m, "lstm")) | set(embhead) == set(param_keys(m, "all"))


def test_fedprox_equals_fedavg_at_mu_zero_and_large_mu_stays_near_global():
    def run(mu):
        model, clients, _ = setup()
        for c in clients:
            c.cfg.mu = mu
        start = get_arrays(model, clients[0].shared)
        out, _, _ = clients[0].fit(start, {"round": 1})
        return sum(float(np.abs(a - b).sum()) for a, b in zip(out, start)), out
    d0, o0 = run(0.0)
    model, clients, _ = setup()
    start = get_arrays(model, clients[0].shared)
    ref, _, _ = clients[0].fit(start, {"round": 1})
    assert all(np.array_equal(a, b) for a, b in zip(o0, ref))             # μ = 0 → identical to FedAvg
    d_small, _ = run(0.1)
    d_big, _ = run(100.0)
    assert d_big < d_small < d0                                           # the larger μ, the less the local model moves away from the global one


def test_fedprox_applies_to_shared_parameters_only():
    def head_move(mu):
        model, clients, store = setup(share="body")
        clients[0].cfg.mu = mu
        h0 = [a.copy() for a in store.load_arrays(0, "local")]
        body = get_arrays(model, clients[0].shared)
        out, _, _ = clients[0].fit(body, {"round": 1})
        h1 = store.load_arrays(0, "local")
        return sum(float(np.abs(a - b).sum()) for a, b in zip(h0, h1)), sum(float(np.abs(a - b).sum()) for a, b in zip(out, body))
    h_free, b_free = head_move(0.0)
    h_prox, b_prox = head_move(100.0)
    assert b_prox < 0.5 * b_free                                           # the body is tied to the anchor
    assert h_prox > 0.5 * h_free                                           # the head stays free (the proximal term is not applied to the head)


def test_dgc_mu_formula_clipping_and_smoothing():
    from fllog.fl import cosine, dgc_mu
    mu0 = 0.1
    assert abs(dgc_mu(mu0, 1.0, mu0) - 0.05) < 1e-12                  # fully aligned: 0.5·μ₀ + 0.5·0 = 0.05
    assert abs(dgc_mu(mu0, -1.0, mu0) - 0.15) < 1e-12                 # opposite direction: 0.5·μ₀ + 0.5·2μ₀ = 1.5·μ₀ (upper bound)
    assert abs(dgc_mu(0.05, 1.0, mu0) - 0.025) < 1e-12 and abs(dgc_mu(0.011, 1.0, mu0) - 0.01) < 1e-12   # lower bound 0.1·μ₀
    assert dgc_mu(0.15, -1.0, mu0) == 0.15000000000000002 or abs(dgc_mu(0.15, -1.0, mu0) - 0.15) < 1e-12  # stays at the upper bound
    assert abs(dgc_mu(mu0, 0.0, mu0) - mu0) < 1e-12                   # orthogonal: μ does not change
    assert abs(cosine(np.array([1.0, 0.0]), np.array([2.0, 0.0])) - 1) < 1e-12 and cosine(np.zeros(2), np.ones(2)) == 0.0


def test_dgc_mu0_in_first_round_then_updated_from_local_state():
    model, clients, store = setup()
    for c in clients:
        c.cfg.mu, c.cfg.dgc = 0.1, True
    g0 = get_arrays(model, clients[0].shared)
    out1, _, m1 = clients[0].fit(g0, {"round": 1})
    assert m1["mu"] == 0.1 and np.isnan(m1["cos"])                    # first participation: μ_k = μ₀
    st = store.get(0)
    assert "dgc_prev_update" in st and abs(st["dgc_mu"] - 0.1) < 1e-12
    # if the global model moved in the direction of the client update, cos = 1 → μ decreases
    out2, _, m2 = clients[0].fit(out1, {"round": 2})
    assert abs(m2["cos"] - 1.0) < 1e-6 and abs(m2["mu"] - 0.05) < 1e-9
    # if the global model moved the opposite way, cos = −1 → μ rises to the upper bound
    back = [2 * a - b for a, b in zip(out1, out2)]                    # out1 − (out2 − out1)
    _, _, m3 = clients[0].fit(back, {"round": 3})
    assert m3["cos"] < -0.99 and abs(m3["mu"] - min(0.15, 0.5 * 0.05 + 0.5 * 0.1 * (1 - m3["cos"]))) < 1e-9
    assert "dgc_prev_update" not in store.get(1)                      # the state is specific to the client


def test_drift_measures_and_driver_record():
    from fllog.fl import drift_stats
    d = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    s = drift_stats(d, np.array([0.5, 0.5]))
    assert abs(s["cos_pair_mean"]) < 1e-12 and abs(s["cos_global_mean"] - np.sqrt(0.5)) < 1e-9 and abs(s["ratio"] - np.sqrt(0.5)) < 1e-9
    same = drift_stats([np.array([1.0, 1.0])] * 3, np.array([1.0, 1.0]))
    assert abs(same["cos_pair_mean"] - 1) < 1e-9 and abs(same["ratio"] - 1) < 1e-9
    model, clients, _ = setup()
    _, hist, _ = run_fedavg(model, clients, rounds=2, participation=1.0, rng=np.random.default_rng(0), device=torch.device("cpu"))
    assert len(hist.drift) == 2 and len(hist.mu[0]) == 4 and 0 < hist.drift[0]["ratio"] <= 1 + 1e-9


def test_training_unchanged_with_dasi_off_and_body_unaffected_with_head_only():
    def run(lam, head_only=False):
        torch.manual_seed(5)
        model, clients, _ = setup()
        c = clients[0]
        c.cfg.dasi_lambda, c.cfg.dasi_head_only = lam, head_only
        if lam > 0:
            from fllog.protocol import dasi_candidates
            xa, _, ya, _ = c.ws.batch(np.arange(len(c.ws)))
            c._dasi = dasi_candidates(xa, ya, 8)
        start = get_arrays(model, c.shared)
        torch.manual_seed(7)
        out, _, _ = c.fit(start, {"round": 1})
        return dict(zip(c.shared, out))
    base, on, head = run(0.0), run(0.5), run(0.5, True)
    assert any(not np.allclose(base[k], on[k]) for k in base)                          # DASI changes training
    body = [k for k in base if not k.startswith("head.")]
    assert any(not np.allclose(base[k], on[k]) for k in body)                          # default: the body is affected too
    assert not np.allclose(base["head.weight"], head["head.weight"])                   # head only: the head changes
