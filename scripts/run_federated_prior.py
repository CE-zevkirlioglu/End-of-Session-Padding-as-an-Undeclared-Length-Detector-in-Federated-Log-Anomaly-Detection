"""Global prior correction (applied after training).

Question: in head sharing (only the head is shared) the model of a client gives low probability to events
that are absent or rare in its own training data but normal at other clients of the federation, and these
sessions turn into false alarms. Does adding a class prior correction to the output scores (logits) of the
client AFTER training reduce these false alarms?

The correction is applied at inference only and does not change training. Every client sends once a vector
of target event counts of length V (π_k) and the server returns the sum (π_g). Only the sum is needed, so the
scheme is compatible with secure aggregation. Two forms are tested:

  full-τ   logit_c += τ · (log π_g,c − log π_k,c)             (logit adjustment / FedLC form)
  mix-λ    logit_c += log((1−λ)·π_k,c + λ·π_g,c) − log π_k,c   (shrinking the local prior towards the global one)

In every evaluation round all correction options are computed from the SAME model, so the comparison is paired.

Usage:
    python scripts/run_federated_prior.py --dataset BGL --scenario dir0.1 --seeds 0 1 2 3 4
    # the same correction applied to FedAvg and to local-only training
    python scripts/run_federated_prior.py --dataset BGL --scenario iid --method fedavg --results-dir federated_prior_all --seeds 0 1 2 3 4
    python scripts/run_federated_prior.py --dataset BGL --scenario iid --method fedavg --rounds 50 --local-samples 4096 --eval-every 5 --results-dir federated_prior_all --seeds 0 1 2 3 4
Output: results/<dir>/<DATASET>/<scenario>_<method>-prior-ls<samples>r<rounds>_s<seed>.{json,npz}
        (.npz key: r<round>__<split>__<maxrank_alarm|score_alarm>__<option>)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fllog.config import load_config  # noqa: E402
from fllog.fl import ClientStateStore, LocalConfig, LogClient, get_arrays, param_keys, run_fedavg, run_local_only, set_arrays  # noqa: E402
from fllog.fleval import decide, load_scenario  # noqa: E402
from fllog.model import LogLSTM  # noqa: E402
from fllog.parsing import PAD_ID, UNK_ID  # noqa: E402
from fllog.paths import RESULTS_DIR  # noqa: E402
from fllog.seed import derive_seed, get_device, set_seed  # noqa: E402
from fllog.train import EvalCache, _aggregate, free_cache, to_device  # noqa: E402
from fllog.windows import WindowSet  # noqa: E402

MODE = "masked"
SHARE = {"head_sharing": "head", "local": "all", "fedavg": "all"}
TAUS = (0.25, 0.5, 1.0, 1.5, 2.0)
LAMBDAS = (0.1, 0.5, 0.9)


def prior_biases(counts: np.ndarray) -> tuple[dict[str, np.ndarray], dict]:
    """counts: K×V target event counts (normal training samples). Returns: option → K×V logit addition.

    Priors are smoothed by +1 (Laplace); nothing is added to the PAD and UNK columns.
    """
    K, V = counts.shape
    c = counts.astype(np.float64)
    pk = (c + 1.0) / (c.sum(1, keepdims=True) + V)
    g = c.sum(0)
    pg = (g + 1.0) / (g.sum() + V)
    out = {"none": np.zeros((K, V))}
    for tau in TAUS:
        out[f"full-{tau:g}"] = tau * (np.log(pg)[None, :] - np.log(pk))
    for lam in LAMBDAS:
        out[f"mix-{lam:g}"] = np.log((1.0 - lam) * pk + lam * pg[None, :]) - np.log(pk)
    for b in out.values():
        b[:, [PAD_ID, UNK_ID]] = 0.0
    seen_g = g > 0
    info = {"locally_absent_events": [int((seen_g & (c[k] == 0)).sum()) for k in range(K)], "events_seen_in_federation": int(seen_g.sum()),
            "locally_absent_global_share": [float(g[seen_g & (c[k] == 0)].sum() / max(g.sum(), 1.0)) for k in range(K)]}
    return {k: v.astype(np.float32) for k, v in out.items()}, info


@torch.no_grad()
def score_batch_multi(model, x, l, y, device, bias: torch.Tensor):
    """Same computation as train._score_batch; an addition is applied to the logits for every option. bias: Q×V."""
    xt, lt, yt = to_device((x, l, y), device)
    logits = model(xt, lt, MODE).float()
    ranks, nlls = [], []
    for q in range(bias.shape[0]):
        lg = logits + bias[q][None, :]
        tgt = torch.log_softmax(lg, dim=1).gather(1, yt.unsqueeze(1)).squeeze(1)
        lg[:, UNK_ID] = float("-inf")
        lg[:, PAD_ID] = float("-inf")
        r = (lg > lg.gather(1, yt.unsqueeze(1))).sum(dim=1)
        ranks.append(r.cpu().numpy()); nlls.append((-tgt).cpu().numpy())
    return ranks, nlls


def evaluate_multi(model, cache: EvalCache, device, session_mask: np.ndarray, bias: np.ndarray, batch_size: int = 8192) -> list[dict]:
    """Same flow as train.evaluate_cached, Q options in one pass. Returns: session summaries per option."""
    model.eval()
    samp = session_mask[cache.pos]
    used = np.unique(cache.inv[samp])
    pos, S = (np.cumsum(session_mask) - 1)[cache.pos[samp]], int(session_mask.sum())
    Q = bias.shape[0]
    rank_u = np.zeros((Q, cache.n_unique), dtype=np.int32)
    nll_u = np.zeros((Q, cache.n_unique), dtype=np.float32)
    bt = torch.from_numpy(bias).to(device)
    for idx in cache.batches(used, batch_size):
        ranks, nlls = score_batch_multi(model, cache.x[idx], cache.l[idx], cache.y[idx], device, bt)
        for q in range(Q):
            rank_u[q, idx], nll_u[q, idx] = ranks[q], nlls[q]
    free_cache(device)
    inv = cache.inv[samp]
    return [_aggregate(rank_u[q][inv], nll_u[q][inv], cache.y_all[samp], pos, S) for q in range(Q)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["HDFS", "BGL", "Thunderbird"])
    ap.add_argument("--scenario", default="dir0.1")
    ap.add_argument("--method", default="head_sharing", choices=list(SHARE), help="head_sharing: head sharing · local: local only (control; no model communication, only counts are shared) · fedavg: the whole model is shared")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--local-samples", type=int, default=32768)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--eval-every", type=int, default=1, help="1: every round · >1: rounds 1, 2, 3, then every eval-every rounds and the last round")
    ap.add_argument("--results-dir", default="federated_prior")
    ap.add_argument("--save-weights", action="store_true", help="also store the weights of the last round (float16)")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    cfg = load_config()
    METHOD = a.method
    W, d, sc = cfg["data"]["window_size"], a.dataset, a.scenario
    E, H = 64, 128
    device = get_device(a.device)
    out = RESULTS_DIR / a.results_dir / d
    out.mkdir(parents=True, exist_ok=True)
    eval_rounds = list(range(1, a.rounds + 1)) if a.eval_every <= 1 else [t for t in sorted(set([1, 2, 3] + list(range(a.eval_every, a.rounds + 1, a.eval_every)) + [a.rounds])) if t <= a.rounds]

    for seed in a.seeds:
        mname = f"{METHOD}-prior-ls{a.local_samples}r{a.rounds}"
        tag = f"{sc}_{mname}_s{seed}"
        if (out / f"{tag}.json").exists():
            print(f"[{d}/{sc}/s{seed}] already exists, skipped", flush=True)
            continue
        t0 = time.time()
        store, client, V, _ = load_scenario(d, sc, seed)
        K = int(client.max()) + 1
        g_max = V - 2
        splits = [s for s in ("validation", "test", "drift") if (store.splits == s).any()]
        sess = {s: store.select(s) for s in splits}
        labels = {s: store.labels[sess[s]] for s in splits}
        owners = {s: client[sess[s]] for s in splits}
        caches = {s: EvalCache(WindowSet(store, sess[s], W, MODE)) for s in splits}
        train = store.select("train", normal_only=True)
        train_ws = [WindowSet(store, train[client[train] == k], W, MODE) for k in range(K)]
        counts = np.stack([np.bincount(w.targets().astype(np.int64), minlength=V)[:V] for w in train_ws])
        biases, prior_info = prior_biases(counts)
        names = list(biases)
        stack = np.stack([biases[n] for n in names])                                        # Q×K×V

        # from here on the same code path as a head sharing run
        set_seed(derive_seed(seed, d, sc, "initial"))
        model = LogLSTM(V, E, H, cfg["model"]["num_layers"], cfg["model"]["dropout"], MODE).to(device)
        keys = param_keys(model, SHARE[METHOD])
        local_keys = [k for k in model.state_dict().keys() if k not in keys]
        init = get_arrays(model, keys)
        init_local = get_arrays(model, local_keys)
        set_seed(derive_seed(seed, d, sc, METHOD))
        lc = LocalConfig(lr=cfg["train"]["lr"], batch_size=a.batch, local_epochs=1, max_local_samples=a.local_samples, mode=MODE)
        state = ClientStateStore()
        clients = [LogClient(k, model, train_ws[k], lc, state, device, SHARE[METHOD], derive_seed(seed, d, sc, METHOD), init_local) for k in range(K)]
        arrays, evals = {}, []
        last = {}

        def evaluate_now(t, params):
            views = {n: {s: {"maxrank_alarm": np.full(len(owners[s]), -1, dtype=np.int64), "score_alarm": np.full(len(owners[s]), -np.inf)} for s in splits} for n in names}
            if METHOD == "fedavg":                                                          # one global model; the correction still uses the own prior of the client
                set_arrays(model, keys, params)
            for k in range(K):
                if METHOD == "local":
                    set_arrays(model, keys, params[k])
                elif METHOD != "fedavg":
                    clients[k].load_for_eval(params)
                for s in splits:
                    m = owners[s] == k
                    if not m.any():
                        continue
                    for n, ev in zip(names, evaluate_multi(model, caches[s], device, m, stack[:, k, :])):
                        views[n][s]["maxrank_alarm"][m] = ev["maxrank_alarm"]
                        views[n][s]["score_alarm"][m] = ev["score_alarm"]
            rec = {"round": t, "result": {}}
            for n in names:
                for s in splits:
                    arrays[f"r{t}__{s}__maxrank_alarm__{n}"] = views[n][s]["maxrank_alarm"].astype(np.int16)
                    v = views[n][s]["score_alarm"]
                    arrays[f"r{t}__{s}__score_alarm__{n}"] = np.where(np.isfinite(v), v, -1.0).astype(np.float32)
                rec["result"][n] = decide(views[n], labels, owners, K, g_max, policy="alarm")
            evals.append(rec)
            b = rec["result"]["none"]
            print(f"[{d}/{sc}/s{seed}] round {t} · test F1 without correction: client threshold {b['client']['split']['test']['pooled']['f1']:.4f} · shared threshold {b['shared']['split']['test']['pooled']['f1']:.4f} · "
                  + " · ".join(f"{n} {rec['result'][n]['client']['split']['test']['pooled']['f1']:.4f}" for n in names[1:]) + f" · {time.time() - t0:5.0f} s", flush=True)
            if t == a.rounds and METHOD != "local":
                last["head"] = [np.array(p, copy=True) for p in params]
            return {}

        if METHOD == "local":
            _, hist = run_local_only(model, clients, a.rounds, init, device, eval_fn=evaluate_now, eval_rounds=eval_rounds)
            cum_mb = [0.0] * a.rounds
        else:
            rng = np.random.default_rng(derive_seed(seed, d, sc, METHOD, "participation"))
            _, hist, counter = run_fedavg(model, clients, a.rounds, 1.0, rng, device, eval_fn=evaluate_now, eval_rounds=eval_rounds)
            cum_mb = [float(x) for x in counter.cumulative_mb()]
        res = {"dataset": d, "scenario": sc, "method": mname, "base_method": METHOD, "seed": seed, "E": E, "H": H, "vocab": V, "K": K, "mode": MODE, "rounds": a.rounds,
               "local_samples": a.local_samples, "batch": a.batch, "lr": cfg["train"]["lr"], "eval_rounds": eval_rounds, "options": names, "taus": list(TAUS), "lambdas": list(LAMBDAS),
               "prior": prior_info, "prior_traffic_bytes": int(2 * K * V * 4), "n_train_samples": [len(w) for w in train_ws], "train_loss": hist.train_loss,
               "cum_mb": cum_mb, "evals": evals, "seconds_total": time.time() - t0, "device": str(device), "torch": torch.__version__}
        json.dump(res, open(out / f"{tag}.json", "w", encoding="utf-8"), ensure_ascii=False)
        np.savez_compressed(out / f"{tag}.npz", **arrays)
        if a.save_weights and METHOD != "local":
            w = {f"head__{k}": v.astype(np.float16) for k, v in zip(keys, last["head"])}
            for k in range(K if local_keys else 0):
                for name, v in zip(local_keys, state.load_arrays(k, "local")):
                    w[f"client{k}__{name}"] = np.asarray(v).astype(np.float16)
            np.savez_compressed(out / f"{tag}_weights.npz", **w)
        print(f"[{d}/{sc}/s{seed}] done: {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
