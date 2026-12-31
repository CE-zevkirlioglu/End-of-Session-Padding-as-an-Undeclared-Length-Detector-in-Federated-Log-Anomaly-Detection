"""Additional experiment: window size sensitivity (HDFS, W = 13 and W = 20; W = 10 as a control).

Identical to the centralized run (scripts/run_centralized.py) except that the window size is given on the
command line. The model, the budget, the seed derivation, the decision rules and the recorded fields are
the same.

Usage:
    python scripts/run_window_sizes.py --windows 13 20 --seeds 0 1 2 3 4
    python scripts/run_window_sizes.py --windows 10 --seeds 0            # comparison with run_centralized.py

One model is trained for every window size, seed and training protocol (masked, padding-inclusive). Every
model is scored with both evaluation protocols (2 × 2). τ and g are selected on the validation set.
Output: results/window_sizes/<DATASET>/W<W>/<arch>_<protocol>_s<seed>.{json,npz,pt}
(npz: worst rank and session score per session in every split; sessions are in the order of st.select(split).)

Faster evaluation: by default validation and test scoring run over the unique (window, target) rows
(fllog.train.EvalCache / evaluate_cached). This path gives the same result as ``evaluate`` and scores
each distinct window once. With ``--full-evaluation`` every sample is scored separately as in run_centralized.py.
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

import fllog.train as _train  # noqa: E402
from fllog.config import load_config  # noqa: E402
from fllog.model import LogLSTM  # noqa: E402
from fllog.paths import PROCESSED_DIR, RESULTS_DIR  # noqa: E402
from fllog.seed import get_device, make_rng, set_seed  # noqa: E402
from fllog.train import EvalCache, best_g, best_tau, evaluate_cached, metrics_at, metrics_tau, pr_auc, train_model  # noqa: E402
from fllog.windows import SessionStore, WindowSet  # noqa: E402

ARCH = {"small": (32, 64), "standard": (64, 128)}
BUDGET = {"HDFS": (250_000, 2_000_000), "BGL": (250_000, 4_000_000)}   # same as run_centralized.py
MODES = ("masked", "padding_included")

_CACHES: dict[int, EvalCache] = {}


def _evaluate_unique(model, ws, device, eval_mode=None, batch_size=8192):
    """Same output as ``fllog.train.evaluate``; the unique-row cache is built once per sample set."""
    c = _CACHES.get(id(ws))
    if c is None:
        c = _CACHES[id(ws)] = EvalCache(ws)
    return evaluate_cached(model, c, device, eval_mode=eval_mode, batch_size=batch_size)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="HDFS", choices=list(BUDGET))
    ap.add_argument("--windows", type=int, nargs="+", default=[13, 20])
    ap.add_argument("--arch", default="standard", choices=list(ARCH))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--modes", nargs="+", default=list(MODES))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=0, help="number of CPU threads (0: PyTorch default)")
    ap.add_argument("--out", default=None, help="output root (default: results/window_sizes)")
    ap.add_argument("--full-evaluation", action="store_true", help="score every sample separately instead of using the unique-row cache")
    a = ap.parse_args()
    if a.threads > 0:
        torch.set_num_threads(a.threads)
    evaluate = _train.evaluate if a.full_evaluation else _evaluate_unique
    if not a.full_evaluation:
        _train.evaluate = _evaluate_unique          # validation inside train_model also runs on the unique rows
    cfg = load_config()
    d = a.dataset
    root = Path(a.out) if a.out else RESULTS_DIR / "window_sizes"
    st = SessionStore.from_parquet(PROCESSED_DIR / d / "sessions" / "sessions.parquet")
    V = json.load(open(PROCESSED_DIR / d / "sessions" / "summary.json", encoding="utf-8"))["vocab_size"]
    device = get_device(a.device)
    E, H = ARCH[a.arch]
    g_max = V - 2
    eval_every, max_samples = BUDGET[d]
    splits = [s for s in ("validation", "test", "drift") if (st.splits == s).any()]
    sess = {s: st.select(s) for s in splits}
    labels = {s: st.labels[sess[s]] for s in splits}
    print(f"[{d}] vocabulary {V} · architecture {a.arch} (E{E}/H{H}) · device {device} · threads {torch.get_num_threads()} · windows {a.windows}", flush=True)

    for W in a.windows:
        out = root / d / f"W{W}"
        out.mkdir(parents=True, exist_ok=True)
        eval_ws = {(s, em): WindowSet(st, sess[s], W, em) for s in splits for em in MODES}
        for seed in a.seeds:
            for mode in a.modes:
                tag = f"{a.arch}_{mode}_s{seed}"
                if (out / f"{tag}.json").exists():
                    print(f"[{d}] W={W} {tag}: record exists, skipped", flush=True)
                    continue
                t0 = time.time()
                set_seed(seed)
                model = LogLSTM(V, E, H, cfg["model"]["num_layers"], cfg["model"]["dropout"], mode).to(device)
                train_ws = WindowSet(st, st.select("train", normal_only=True), W, mode)
                val_loss_ws = WindowSet(st, st.select("validation", normal_only=True), W, mode)
                val_ws = eval_ws[("validation", mode)]
                print(f"[{d}] W={W} {tag}: training samples {len(train_ws):,} (PAD target {int(train_ws.is_end.sum()):,})", flush=True)
                info, log = train_model(model, train_ws, val_loss_ws, val_ws, labels["validation"], device, lr=cfg["train"]["lr"], batch_size=1024,
                                        max_samples=max_samples, eval_every=eval_every, rng=make_rng(seed, d, "centralized", mode), g_max=g_max)
                res = {"dataset": d, "window": W, "arch": a.arch, "E": E, "H": H, "vocab": V, "train_mode": mode, "seed": seed,
                       "params": model.parameter_counts(), "train": info, "log": log.__dict__, "eval": {}, "device": str(device),
                       "threads": torch.get_num_threads(), "torch": torch.__version__, "n_train_samples": len(train_ws),
                       "n_train_pad_targets": int(train_ws.is_end.sum()), "evaluation": "full" if a.full_evaluation else "unique rows"}
                arrays = {}
                for em in MODES:
                    ev = {s: evaluate(model, eval_ws[(s, em)], device, eval_mode=em) for s in splits}
                    cell = {"g": {}, "tau": {}, "splits": {}}
                    for pol in ("alarm", "mask"):
                        g, _ = best_g(ev["validation"][f"maxrank_{pol}"], labels["validation"], g_max)
                        tau, _ = best_tau(ev["validation"][f"score_{pol}"], labels["validation"])
                        cell["g"][pol] = g; cell["tau"][pol] = tau
                        for s in splits:
                            mr = ev[s][f"maxrank_{pol}"]
                            sc = ev[s][f"score_{pol}"]
                            m = metrics_tau(sc, labels[s], tau)                      # primary decision rule: probability threshold τ
                            m.update({"pr_auc": pr_auc(sc, labels[s]), "topg": metrics_at(mr, labels[s], g), "g9": metrics_at(mr, labels[s], 9),
                                      "unscored_sessions": int((ev[s][f"n_scored_{pol}"] == 0).sum()),
                                      "unscored_anomalous": int(((ev[s][f"n_scored_{pol}"] == 0) & (labels[s] == 1)).sum())})
                            cell["splits"].setdefault(s, {})[pol] = m
                            arrays[f"{em}__{s}__{pol}"] = mr.astype(np.int16)
                            arrays[f"{em}__{s}__{pol}__score"] = np.where(np.isfinite(sc), sc, -1.0).astype(np.float32)
                    for s in splits:
                        cell["splits"][s]["nll"] = ev[s]["nll"]; cell["splits"][s]["top1"] = ev[s]["top1_acc"]; cell["splits"][s]["n_samples"] = ev[s]["n_samples"]
                    res["eval"][em] = cell
                    tm = cell["splits"]["test"]["alarm"]
                    print(f"[{d}] W={W} {tag} · evaluation {em:17s}: τ={cell['tau']['alarm']:.2f} · test P {tm['precision']:.4f} R {tm['recall']:.4f} F1 {tm['f1']:.4f} "
                          f"FPR {tm['fpr']:.4f} PR-AUC {tm['pr_auc']:.4f} | top-g (g={cell['g']['alarm']}) F1 {tm['topg']['f1']:.4f}", flush=True)
                res["seconds_total"] = time.time() - t0
                np.savez_compressed(out / f"{tag}.npz", **arrays)
                torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out / f"{tag}.pt")
                json.dump(res, open(out / f"{tag}.json", "w", encoding="utf-8"), ensure_ascii=False)   # json last: its presence shows that the run has finished
                print(f"[{d}] W={W} {tag} done: {time.time() - t0:.0f} s", flush=True)
                _CACHES.pop(id(train_ws), None); _CACHES.pop(id(val_loss_ws), None)


if __name__ == "__main__":
    main()
