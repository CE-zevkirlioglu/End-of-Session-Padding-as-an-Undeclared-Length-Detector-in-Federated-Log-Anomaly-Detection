"""Centralized LSTM baseline and measurement of the padding inflation (Δpad).

Usage:
    python scripts/run_centralized.py --dataset HDFS --arch standard --seeds 0 1 2
    python scripts/run_centralized.py --dataset BGL  --arch standard --seeds 0 1 2

One model is trained for every seed and every training protocol (masked, padding-inclusive). Every
model is scored with both evaluation protocols (2 × 2). g is selected on the validation set.
Output: results/centralized/<DATASET>/<arch>_<protocol>_s<seed>.{json,npz,pt}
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
from fllog.model import LogLSTM  # noqa: E402
from fllog.paths import PROCESSED_DIR, RESULTS_DIR  # noqa: E402
from fllog.seed import get_device, make_rng, set_seed  # noqa: E402
from fllog.train import best_g, best_tau, evaluate, metrics_at, metrics_tau, pr_auc, train_model  # noqa: E402
from fllog.windows import SessionStore, WindowSet  # noqa: E402

ARCH = {"small": (32, 64), "standard": (64, 128)}
BUDGET = {  # (validation every this many samples, total training samples)
    "HDFS": (250_000, 2_000_000),
    "BGL": (250_000, 4_000_000),
    "Thunderbird": (1_000_000, 16_000_000),    # vocabulary of 1,700 events: longer training to learn rare events
}
MODES = ("masked", "padding_included")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["HDFS", "BGL", "Thunderbird"])
    ap.add_argument("--arch", default="standard", choices=list(ARCH))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--modes", nargs="+", default=list(MODES))
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    cfg = load_config()
    W = cfg["data"]["window_size"]
    d = a.dataset
    out = RESULTS_DIR / "centralized" / d
    out.mkdir(parents=True, exist_ok=True)
    st = SessionStore.from_parquet(PROCESSED_DIR / d / "sessions" / "sessions.parquet")
    V = json.load(open(PROCESSED_DIR / d / "sessions" / "summary.json", encoding="utf-8"))["vocab_size"]
    device = get_device(a.device)
    E, H = ARCH[a.arch]
    g_max = V - 2            # no upper bound on g: the best g on BGL is above 100
    eval_every, max_samples = BUDGET[d]
    splits = [s for s in ("validation", "test", "drift") if (st.splits == s).any()]
    sess = {s: st.select(s) for s in splits}
    labels = {s: st.labels[sess[s]] for s in splits}
    print(f"[{d}] vocabulary {V} · architecture {a.arch} (E{E}/H{H}) · device {device} · g_max {g_max}", flush=True)

    for seed in a.seeds:
        for mode in a.modes:
            tag = f"{a.arch}_{mode}_s{seed}"
            t0 = time.time()
            set_seed(seed)
            model = LogLSTM(V, E, H, cfg["model"]["num_layers"], cfg["model"]["dropout"], mode).to(device)
            train_ws = WindowSet(st, st.select("train", normal_only=True), W, mode)
            val_loss_ws = WindowSet(st, st.select("validation", normal_only=True), W, mode)
            val_ws = WindowSet(st, sess["validation"], W, mode)
            print(f"[{d}] {tag}: training samples {len(train_ws):,}", flush=True)
            info, log = train_model(model, train_ws, val_loss_ws, val_ws, labels["validation"], device, lr=cfg["train"]["lr"], batch_size=1024,
                                    max_samples=max_samples, eval_every=eval_every, rng=make_rng(seed, d, "centralized", mode), g_max=g_max)
            res = {"dataset": d, "arch": a.arch, "E": E, "H": H, "vocab": V, "train_mode": mode, "seed": seed, "params": model.parameter_counts(),
                   "train": info, "log": log.__dict__, "eval": {}, "device": str(device), "n_train_samples": len(train_ws)}
            arrays = {}
            for em in MODES:
                ev = {s: evaluate(model, WindowSet(st, sess[s], W, em), device, eval_mode=em) for s in splits}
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
                print(f"[{d}] {tag} · evaluation {em:17s}: τ={cell['tau']['alarm']:.2f} · test P {tm['precision']:.4f} R {tm['recall']:.4f} F1 {tm['f1']:.4f} FPR {tm['fpr']:.4f} "
                      f"PR-AUC {tm['pr_auc']:.4f} | top-g (g={cell['g']['alarm']}) F1 {tm['topg']['f1']:.4f}", flush=True)
            res["seconds_total"] = time.time() - t0
            json.dump(res, open(out / f"{tag}.json", "w", encoding="utf-8"), ensure_ascii=False)
            np.savez_compressed(out / f"{tag}.npz", **arrays)
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out / f"{tag}.pt")
            print(f"[{d}] {tag} done: {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
