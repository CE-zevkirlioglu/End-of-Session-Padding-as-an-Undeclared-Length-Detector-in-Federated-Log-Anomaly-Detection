"""Padding protocol study in the federated setting: the same run is evaluated under both protocols.

Same training path as run_federated_prior.py (same initial seed, same sampling, same round schedule, same nine
prior correction options). The only difference is the protocol:

  --train masked            PAD never enters the model and is never a target (masked protocol)
  --train padding_included  PAD is an ordinary symbol. A session shorter than the window (L ≤ W) produces an
                            end-of-session sample whose target is PAD, and PAD takes part in the loss, the
                            ranking and the metric (the common practice)

In every evaluation round the model is scored under BOTH protocols, so the 2 × 2 table of the centralized
study (training protocol × evaluation protocol) is also built in the federated setting. Output goes to four
directories:

  results/protocols_<t><e>/<DATASET>/<scenario>_<method>-prior-ls<samples>r<rounds>_s<seed>.{json,npz}
      t = training protocol, e = evaluation protocol; m = masked, p = padding-inclusive
      mm: masked protocol · pp: common practice · mp, pm: cross evaluation

The prior correction counts are taken from the samples of the training protocol. Nothing is added to the PAD and UNK columns.

Usage:
    python scripts/run_federated_protocols.py --dataset HDFS --scenario dir0.1 --method head_sharing --train padding_included --seeds 0 1 2 3 4
    python scripts/run_federated_protocols.py --dataset BGL --scenario iid --method fedavg --rounds 50 --local-samples 4096 --eval-every 5 --train padding_included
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fllog.config import load_config  # noqa: E402
from fllog.fl import ClientStateStore, LocalConfig, LogClient, get_arrays, param_keys, run_fedavg, run_local_only, set_arrays  # noqa: E402
from fllog.fleval import decide, load_scenario  # noqa: E402
from fllog.model import LogLSTM  # noqa: E402
from fllog.parsing import PAD_ID, UNK_ID  # noqa: E402
from fllog.paths import RESULTS_DIR  # noqa: E402
from fllog.seed import derive_seed, get_device, set_seed  # noqa: E402
from fllog.train import EvalCache, _aggregate, free_cache, to_device  # noqa: E402
from fllog.windows import WindowSet  # noqa: E402
from run_federated_prior import LAMBDAS, SHARE, TAUS, prior_biases  # noqa: E402

MODES = {"m": "masked", "p": "padding_included"}
CODE = {v: k for k, v in MODES.items()}


@torch.no_grad()
def score_batch_multi(model, x, l, y, device, bias: torch.Tensor, mode: str):
    """Same computation as train._score_batch (protocol ``mode``); an addition is applied to the logits for every option."""
    xt, lt, yt = to_device((x, l, y), device)
    logits = model(xt, lt, mode).float()
    ranks, nlls = [], []
    for q in range(bias.shape[0]):
        lg = logits + bias[q][None, :]
        tgt = torch.log_softmax(lg, dim=1).gather(1, yt.unsqueeze(1)).squeeze(1)
        lg[:, UNK_ID] = float("-inf")
        if mode == "masked":
            lg[:, PAD_ID] = float("-inf")
        r = (lg > lg.gather(1, yt.unsqueeze(1))).sum(dim=1)
        ranks.append(r.cpu().numpy()); nlls.append((-tgt).cpu().numpy())
    return ranks, nlls


def evaluate_multi(model, cache: EvalCache, device, session_mask: np.ndarray, bias: np.ndarray, mode: str, batch_size: int = 8192) -> list[dict]:
    model.eval()
    samp = session_mask[cache.pos]
    used = np.unique(cache.inv[samp])
    pos, S = (np.cumsum(session_mask) - 1)[cache.pos[samp]], int(session_mask.sum())
    Q = bias.shape[0]
    rank_u = np.zeros((Q, cache.n_unique), dtype=np.int32)
    nll_u = np.zeros((Q, cache.n_unique), dtype=np.float32)
    bt = torch.from_numpy(bias).to(device)
    for idx in cache.batches(used, batch_size):
        ranks, nlls = score_batch_multi(model, cache.x[idx], cache.l[idx], cache.y[idx], device, bt, mode)
        for q in range(Q):
            rank_u[q, idx], nll_u[q, idx] = ranks[q], nlls[q]
    free_cache(device)
    inv = cache.inv[samp]
    return [_aggregate(rank_u[q][inv], nll_u[q][inv], cache.y_all[samp], pos, S) for q in range(Q)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["HDFS", "BGL", "Thunderbird"])
    ap.add_argument("--scenario", default="dir0.1")
    ap.add_argument("--method", default="head_sharing", choices=list(SHARE))
    ap.add_argument("--train", required=True, choices=list(CODE))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--local-samples", type=int, default=32768)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--results-prefix", default="protocols_")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    cfg = load_config()
    METHOD, TRAIN = a.method, a.train
    W, d, sc = cfg["data"]["window_size"], a.dataset, a.scenario
    E, H = 64, 128
    device = get_device(a.device)
    outs = {e: RESULTS_DIR / f"{a.results_prefix}{CODE[TRAIN]}{e}" / d for e in MODES}
    for o in outs.values():
        o.mkdir(parents=True, exist_ok=True)
    eval_rounds = list(range(1, a.rounds + 1)) if a.eval_every <= 1 else [t for t in sorted(set([1, 2, 3] + list(range(a.eval_every, a.rounds + 1, a.eval_every)) + [a.rounds])) if t <= a.rounds]

    for seed in a.seeds:
        mname = f"{METHOD}-prior-ls{a.local_samples}r{a.rounds}"
        tag = f"{sc}_{mname}_s{seed}"
        if all((o / f"{tag}.json").exists() for o in outs.values()):
            print(f"[{d}/{sc}/{mname}/{TRAIN}/s{seed}] already exists, skipped", flush=True)
            continue
        t0 = time.time()
        store, client, V, _ = load_scenario(d, sc, seed)
        K = int(client.max()) + 1
        g_max = V - 2
        splits = [s for s in ("validation", "test", "drift") if (store.splits == s).any()]
        sess = {s: store.select(s) for s in splits}
        labels = {s: store.labels[sess[s]] for s in splits}
        owners = {s: client[sess[s]] for s in splits}
        caches = {e: {s: EvalCache(WindowSet(store, sess[s], W, MODES[e])) for s in splits} for e in MODES}
        train = store.select("train", normal_only=True)
        train_ws = [WindowSet(store, train[client[train] == k], W, TRAIN) for k in range(K)]
        counts = np.stack([np.bincount(w.targets().astype(np.int64), minlength=V)[:V] for w in train_ws])
        biases, prior_info = prior_biases(counts)
        names = list(biases)
        stack = np.stack([biases[n] for n in names])                                        # Q×K×V

        set_seed(derive_seed(seed, d, sc, "initial"))
        model = LogLSTM(V, E, H, cfg["model"]["num_layers"], cfg["model"]["dropout"], TRAIN).to(device)
        keys = param_keys(model, SHARE[METHOD])
        local_keys = [k for k in model.state_dict().keys() if k not in keys]
        init = get_arrays(model, keys)
        init_local = get_arrays(model, local_keys)
        set_seed(derive_seed(seed, d, sc, METHOD))
        lc = LocalConfig(lr=cfg["train"]["lr"], batch_size=a.batch, local_epochs=1, max_local_samples=a.local_samples, mode=TRAIN)
        state = ClientStateStore()
        clients = [LogClient(k, model, train_ws[k], lc, state, device, SHARE[METHOD], derive_seed(seed, d, sc, METHOD), init_local) for k in range(K)]
        arrays = {e: {} for e in MODES}
        evals = {e: [] for e in MODES}

        def evaluate_now(t, params):
            views = {e: {n: {s: {"maxrank_alarm": np.full(len(owners[s]), -1, dtype=np.int64), "score_alarm": np.full(len(owners[s]), -np.inf)} for s in splits} for n in names} for e in MODES}
            if METHOD == "fedavg":
                set_arrays(model, keys, params)
            for k in range(K):
                if METHOD == "local":
                    set_arrays(model, keys, params[k])
                elif METHOD != "fedavg":
                    clients[k].load_for_eval(params)
                for e, mode in MODES.items():
                    for s in splits:
                        m = owners[s] == k
                        if not m.any():
                            continue
                        for n, ev in zip(names, evaluate_multi(model, caches[e][s], device, m, stack[:, k, :], mode)):
                            views[e][n][s]["maxrank_alarm"][m] = ev["maxrank_alarm"]
                            views[e][n][s]["score_alarm"][m] = ev["score_alarm"]
            msg = []
            for e in MODES:
                rec = {"round": t, "result": {}}
                for n in names:
                    for s in splits:
                        arrays[e][f"r{t}__{s}__maxrank_alarm__{n}"] = views[e][n][s]["maxrank_alarm"].astype(np.int16)
                        v_ = views[e][n][s]["score_alarm"]
                        arrays[e][f"r{t}__{s}__score_alarm__{n}"] = np.where(np.isfinite(v_), v_, -1.0).astype(np.float32)
                    rec["result"][n] = decide(views[e][n], labels, owners, K, g_max, policy="alarm")
                evals[e].append(rec)
                b = rec["result"]["none"]
                msg.append(f"{CODE[TRAIN]}{e}: client {b['client']['split']['test']['pooled']['f1']:.4f} shared {b['shared']['split']['test']['pooled']['f1']:.4f}")
            print(f"[{d}/{sc}/{mname}/s{seed}] round {t} · test F1 without correction · " + " · ".join(msg) + f" · {time.time() - t0:5.0f} s", flush=True)
            return {}

        if METHOD == "local":
            _, hist = run_local_only(model, clients, a.rounds, init, device, eval_fn=evaluate_now, eval_rounds=eval_rounds)
            cum_mb = [0.0] * a.rounds
        else:
            rng = np.random.default_rng(derive_seed(seed, d, sc, METHOD, "participation"))
            _, hist, counter = run_fedavg(model, clients, a.rounds, 1.0, rng, device, eval_fn=evaluate_now, eval_rounds=eval_rounds)
            cum_mb = [float(x) for x in counter.cumulative_mb()]
        for e, mode in MODES.items():
            res = {"dataset": d, "scenario": sc, "method": mname, "base_method": METHOD, "seed": seed, "E": E, "H": H, "vocab": V, "K": K,
                   "mode": TRAIN, "train_protocol": TRAIN, "eval_protocol": mode, "rounds": a.rounds, "local_samples": a.local_samples, "batch": a.batch,
                   "lr": cfg["train"]["lr"], "eval_rounds": eval_rounds, "options": names, "taus": list(TAUS), "lambdas": list(LAMBDAS), "prior": prior_info,
                   "prior_traffic_bytes": int(2 * K * V * 4), "n_train_samples": [len(w) for w in train_ws], "pad_target_train_samples": [int(w.is_end.sum()) for w in train_ws],
                   "view": [], "train_loss": hist.train_loss, "cum_mb": cum_mb, "evals": evals[e], "seconds_total": time.time() - t0, "device": str(device), "torch": torch.__version__}
            np.savez_compressed(outs[e] / f"{tag}.npz", **arrays[e])
            json.dump(res, open(outs[e] / f"{tag}.json", "w", encoding="utf-8"), ensure_ascii=False)
        print(f"[{d}/{sc}/{mname}/{TRAIN}/s{seed}] done: {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
