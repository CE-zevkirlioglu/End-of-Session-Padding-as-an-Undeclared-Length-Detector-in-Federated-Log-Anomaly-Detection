"""Padding protocol study in the federated setting: tables are produced from the run files.

Cells (training protocol, evaluation protocol): mm = masked/masked (masked protocol), pp = padding-inclusive/padding-inclusive
(common practice), mp and pm = cross evaluation. Δpad = F1(pp) − F1(mm).

For mm the stored runs of the earlier masked study are used when present (all four methods). The retrained runs under
protocols_mm serve only the reproducibility check and the mp cell.

Arrangements (all selected without looking at test data):
  plain             no prior correction, client threshold          (primary)
  plain-shared      no prior correction, shared threshold
  calibrated        calibrated arrangement (prior correction + threshold scheme, by out-of-fold validation F1)
  calibrated+short  calibrated + short-session bound (mm only; the padding signal taken through the declared channel)

Usage: python scripts/report_federated_protocols.py --out DIR [--cache DIR] [--jobs 4]
"""

from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import threshold_schemes as E  # noqa: E402
from decision_common import CODES, Run  # noqa: E402

W = 10
SETS = [("HDFS", "iid"), ("HDFS", "dir0.1"), ("BGL", "iid"), ("BGL", "dir0.1"), ("BGL", "natural")]
METHODS = {"head_sharing-r6": "head_sharing-prior-ls32768r6", "fedavg-r6": "fedavg-prior-ls32768r6", "fedavg-r50": "fedavg-prior-ls4096r50", "local-r6": "local-prior-ls32768r6"}
STORED = ("federated_prior_ext", "federated_prior_all", "federated_prior_b", "federated_prior")  # stored masked runs: federated_prior_b if present, otherwise federated_prior
CELLS = ("mm", "mp", "pm", "pp")
RES = CODES / "results"


def find(cell: str, d: str, sc: str, method: str, seed: int, new_only: bool = False) -> Path | None:
    """Run file of the cell. For mm the stored runs of the earlier masked study come first; if absent (or with new_only) protocols_mm."""
    name = f"{sc}_{METHODS[method]}_s{seed}.json"
    dirs = [f"protocols_{cell}"]
    if cell == "mm" and not new_only:
        dirs = list(STORED) + dirs
    for rd in dirs:
        p = RES / rd / d / name
        if p.exists() and p.with_suffix(".npz").exists():
            return p
    return None


def short_signal(S: dict) -> tuple[np.ndarray, int]:
    L = np.diff(S["offsets"])
    tr = (S["splits"] == "train") & (S["labels"] == 0)
    lmin = int(L[tr].min())
    return L < lmin, lmin


def mcnemar(pa: np.ndarray, pb: np.ndarray, y: np.ndarray) -> dict:
    from scipy import stats
    ca, cb = pa == y, pb == y
    b, c = int((ca & ~cb).sum()), int((~ca & cb).sum())
    p = float(stats.binomtest(b, b + c, 0.5).pvalue) if b + c > 0 else float("nan")
    return {"mc_only_a_correct": b, "mc_only_b_correct": c, "mc_p": p}


def process(args) -> dict:
    d, sc, method, seed = args
    rows, by_length, client, mc, repro = [], [], [], [], []
    preds = {}
    scen = {}
    for cell in CELLS:
        p = find(cell, d, sc, method, seed)
        if p is None:
            continue
        run = Run(str(p), scen)
        L = np.diff(run.S["offsets"])[run.sess["test"]]
        short = L <= W
        y, own = run.y["test"], run.own["test"]
        meta = {**run.meta, "cell": cell, "source": p.parent.parent.name}
        sel0 = run.select()
        arrangements = [("plain", sel0, sel0["choice"]["none"], None), ("plain-shared", sel0, sel0["choice"]["none-shared"], None), ("calibrated", sel0, sel0["choice"]["sel-calibrated"], None)]
        if cell == "mm":
            short_all, lmin = short_signal(run.S)
            bound_flag = {s: short_all[run.sess[s]] for s in run.splits}
            selk = run.select(bound_flag) if any(v.any() for v in bound_flag.values()) else sel0
            arrangements.append(("calibrated+short", selk, selk["choice"]["sel-calibrated"], bound_flag))
        for arrangement, sel, cfg, force in arrangements:
            pred = run.predict(sel, cfg, "test", force)
            preds[(cell, arrangement)] = pred
            rows.append({**meta, "arrangement": arrangement, "selected": f"{cfg[0]} + {cfg[1]}", "round": sel["best"][cfg]["round"], "cv_f1": sel["best"][cfg]["cv_f1"], **run.score(pred, "test")})
            for group, m in (("short", short), ("long", ~short)):
                by_length.append({**meta, "arrangement": arrangement, "group": group, "anomalous": int((m & y).sum()), "anomalous_caught": int((m & y & pred).sum()),
                             "normal": int((m & ~y).sum()), "normal_alarm": int((m & ~y & pred).sum())})
            if arrangement == "plain":
                pad_train = run.run.get("pad_target_train_samples")
                for k in range(run.K):
                    mk = own == k
                    c = E.conf(pred[mk], y[mk])
                    client.append({**meta, "arrangement": arrangement, "client": k, **E.metrics(c), "test_sessions": int(mk.sum()), "test_anomalous": int((mk & y).sum()),
                                    "short_normal": int((mk & short & ~y).sum()), "short_anomalous": int((mk & short & y).sum()),
                                    "short_normal_alarm": int((mk & short & ~y & pred).sum()), "short_anomalous_caught": int((mk & short & y & pred).sum()),
                                    "pad_target_train": (int(pad_train[k]) if pad_train else -1), "train_sample_count": int(run.run["n_train_samples"][k])})
        if cell == "mm":
            pn = find("mm", d, sc, method, seed, new_only=True)
            if pn is not None and pn != p:
                rn = Run(str(pn), scen)
                sn = rn.select()
                for arrangement, key in (("plain", "none"), ("calibrated", "sel-calibrated")):
                    f_new = rn.score(rn.predict(sn, sn["choice"][key], "test"), "test")["f1"]
                    f_old = [r for r in rows if r["cell"] == "mm" and r["arrangement"] == arrangement][0]["f1"]
                    repro.append({"d": d, "sc": sc, "method": method, "seed": seed, "arrangement": arrangement, "f1_stored": f_old, "f1_new": f_new, "diff": f_new - f_old,
                                  "source_stored": p.parent.parent.name})
    y = None
    if ("pp", "plain") in preds and ("mm", "plain") in preds:
        p = find("pp", d, sc, method, seed)
        run = Run(str(p), scen)
        y = run.y["test"]
        for arrangement in ("plain", "plain-shared", "calibrated"):
            mc.append({"d": d, "sc": sc, "method": method, "seed": seed, "arrangement": arrangement, **mcnemar(preds[("pp", arrangement)], preds[("mm", arrangement)], y)})
    g = {(r["cell"], r["arrangement"]): 100 * r["f1"] for r in rows}
    print(f"[{d}/{sc}/{method}/s{seed}] " + " · ".join(f"{c} {g[(c, 'plain')]:.2f}" for c in CELLS if (c, "plain") in g)
          + (f" · mm calibrated+short {g[('mm', 'calibrated+short')]:.2f}" if ("mm", "calibrated+short") in g else "") + (f" · pp calibrated {g[('pp', 'calibrated')]:.2f}" if ("pp", "calibrated") in g else ""), flush=True)
    return {"rows": rows, "by_length": by_length, "client": client, "mc": mc, "repro": repro}


def rule_rows(args) -> list[dict]:
    """Pooled frequency rule (shared threshold) under the two protocols. Padding-inclusive: sessions with L ≤ W get an
    end-of-session event whose frequency is the number of short normal training sessions (the counterpart of the PAD target in the model)."""
    d, sc, seed = args
    S = E.load_scenario(d, sc, seed)
    ev, off = S["events"], S["offsets"]
    n, V = len(off) - 1, int(ev.max()) + 1
    L = np.diff(off)
    sid = np.repeat(np.arange(n), L)
    tr = (S["splits"] == "train") & (S["labels"] == 0)
    freq = np.bincount(ev[tr[sid]], minlength=V).astype(float)
    freq[0] = float((tr & (L <= W)).sum())                       # PAD = end-of-session event
    val, te = S["splits"] == "validation", S["splits"] == "test"
    yv, yt = S["labels"][val] == 1, S["labels"][te] == 1
    bound_flag, lmin = short_signal(S)
    out = []
    for prot in ("masked", "padding-inclusive", "masked + short-session bound"):
        f = freq.copy()
        if prot != "padding-inclusive":
            f[0] = np.inf                                        # PAD does not enter the ranking
        rank = np.empty(V, dtype=np.int64)
        rank[np.argsort(-f, kind="stable")] = np.arange(V)
        rank[f == 0] = 10_000
        rank[1] = 10_000
        mr = np.full(n, -1, dtype=np.int64)
        np.maximum.at(mr, sid, rank[ev])
        if prot == "padding-inclusive":
            mr = np.where(L <= W, np.maximum(mr, rank[0]), mr)
        if prot.endswith("bound"):
            mr = np.where(bound_flag, 10_000, mr)
        g, vf = E.best_g(mr[val], yv, V)
        pred = mr[te] >= g
        short = (L <= W)[te]
        out.append({"d": d, "sc": sc, "seed": seed, "protocol": prot, "val_f1": vf, **E.metrics(E.conf(pred, yt)), "lmin": lmin, "short_normal_in_train": int(freq[0]),
                    "short_anomalous": int((short & yt).sum()), "short_anomalous_caught": int((short & yt & pred).sum()),
                    "short_normal": int((short & ~yt).sum()), "short_normal_alarm": int((short & ~yt & pred).sum())})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(CODES / "outputs" / "tables"))
    ap.add_argument("--prefix", default="protocols_")
    ap.add_argument("--cache", default="")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--rule", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cache = Path(a.cache) if a.cache else None
    todo, done = [], {}
    for d, sc in SETS:
        for method in METHODS:
            for seed in range(5):
                if find("pp", d, sc, method, seed) is None:
                    continue
                key = (d, sc, method, seed)
                cn = "__".join(map(str, key)) + "__" + "".join(c for c in CELLS if find(c, d, sc, method, seed) is not None) + ("N" if find("mm", d, sc, method, seed, new_only=True) is not None else "") + ".json"
                if cache is not None and (cache / cn).exists():
                    done[key] = json.load(open(cache / cn, encoding="utf-8"))
                else:
                    todo.append((key, cn))
    if todo:
        with Pool(a.jobs) as pool:
            for (key, cn), r in zip(todo, pool.imap(process, [k for k, _ in todo], chunksize=1)):
                done[key] = r
                if cache is not None:
                    cache.mkdir(parents=True, exist_ok=True)
                    json.dump(r, open(cache / cn, "w", encoding="utf-8"), ensure_ascii=False)
    for name, fn in (("rows", "per_run"), ("by_length", "short_long_raw"), ("client", "per_client_raw"), ("mc", "mcnemar"), ("repro", "reproduction_raw")):
        pd.DataFrame([r for k in sorted(done) for r in done[k][name]]).to_csv(out / f"{a.prefix}{fn}.csv", index=False)
    if a.rule:
        keys = [(d, sc, s) for d, sc in SETS for s in ([0] if sc == "natural" else range(5))]
        with Pool(a.jobs) as pool:
            R = [r for rs in pool.map(rule_rows, keys) for r in rs]
        pd.DataFrame(R).to_csv(out / f"{a.prefix}rule_raw.csv", index=False)
    print("runs:", len(done))


if __name__ == "__main__":
    main()
