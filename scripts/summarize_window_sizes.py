"""Additional experiment, summary: window size sensitivity and test sessions unseen in training (HDFS).

Usage:
    python scripts/summarize_window_sizes.py                       # W = 10 (run_centralized.py runs), 13, 20
    python scripts/summarize_window_sizes.py --windows 10 13 20 --out <dir>

Input : results/centralized/HDFS/<arch>_<protocol>_s<seed>.{json,npz}             (W = 10, run_centralized.py)
        results/window_sizes/HDFS/W<W>/<arch>_<protocol>_s<seed>.{json,npz}       (run_window_sizes.py)
Output: window_per_run.csv         one row per run × evaluation protocol
        window_summary.csv         2 × 2 cells, Δpad, confidence interval and exposure counts per window size
        unseen_summary.csv         the same measures on test sessions whose sequence does not occur in normal training
        window_length_groups.csv   share of flagged sessions by session length group

The decision rule is the one of the centralized report (scripts/report_centralized.py): for every run and
evaluation protocol the probability threshold τ and Top-g are tuned on the validation set, the rule with the
higher validation F1 is selected (τ on ties) and test decisions are made with it. The UNK policy is alarm.

An unseen test session is one whose full event sequence occurs in no normal training session. The threshold
and the rule are selected on the whole validation set and only the measures are computed on this subset. The
share of anomalous sessions in the subset is very high, so precision and F1 cannot be compared directly with
those on the whole test set. Recall and the false alarm rate are not affected by the class share.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fllog.paths import TABLE_DIR, PROCESSED_DIR, RESULTS_DIR  # noqa: E402
from fllog.train import best_g, best_tau  # noqa: E402
from fllog.windows import SessionStore  # noqa: E402

MODES = ("masked", "padding_included")
CELLS = {"mm": ("masked", "masked"), "mp": ("masked", "padding_included"), "pm": ("padding_included", "masked"), "pp": ("padding_included", "padding_included")}


def metrics(pred: np.ndarray, y: np.ndarray) -> dict:
    tp, fp, fn, tn = int((pred & y).sum()), int((pred & ~y).sum()), int((~pred & y).sum()), int((~pred & ~y).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0, "fpr": fp / (fp + tn) if fp + tn else float("nan"), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, nargs="+", default=[10, 13, 20])
    ap.add_argument("--arch", default="standard")
    ap.add_argument("--w10-root", default=None, help="directory of the W = 10 runs (default: results/centralized/HDFS)")
    ap.add_argument("--root", default=None, help="root of the additional runs (default: results/window_sizes)")
    ap.add_argument("--out", default=None, help="directory where the tables are written (default: outputs/tables)")
    a = ap.parse_args()
    d = "HDFS"
    root = Path(a.root) if a.root else RESULTS_DIR / "window_sizes"
    w10 = Path(a.w10_root) if a.w10_root else RESULTS_DIR / "centralized" / d
    out = Path(a.out) if a.out else TABLE_DIR
    out.mkdir(parents=True, exist_ok=True)

    st = SessionStore.from_parquet(PROCESSED_DIR / d / "sessions" / "sessions.parquet")
    L = st.lengths
    seqs = [st.events[st.offsets[i]:st.offsets[i + 1]].tobytes() for i in range(len(st))]
    tr_n, va, te = st.select("train", normal_only=True), st.select("validation"), st.select("test")
    seen_set = {seqs[i] for i in tr_n}
    y = {"validation": st.labels[va] == 1, "test": st.labels[te] == 1}
    seen = np.array([seqs[i] in seen_set for i in te])          # test sessions whose sequence occurs in normal training
    len_te = L[te]
    l_min = int(L[tr_n].min())                                  # shortest normal training session (HDFS: 13 events)
    print(f"test {len(te):,} sessions · anomalous {int(y['test'].sum()):,} · unseen normal {int((~y['test'] & ~seen).sum()):,} · unseen anomalous {int((y['test'] & ~seen).sum()):,}")

    rows = []
    for W in a.windows:
        folder = w10 if W == 10 else root / d / f"W{W}"
        files = sorted(folder.glob(f"{a.arch}_*.json"))
        if not files:
            print(f"W = {W}: no run record ({folder})")
            continue
        short = len_te <= W
        for f in files:
            r = json.load(open(f, encoding="utf-8"))
            z = np.load(f.with_suffix(".npz"))
            for em in MODES:
                mr = {s: z[f"{em}__{s}__alarm"].astype(np.int64) for s in y}
                sc = {s: z[f"{em}__{s}__alarm__score"].astype(np.float64) for s in y}
                g, vg = best_g(mr["validation"], st.labels[va], r["vocab"] - 2)
                tau, vt = best_tau(np.where(sc["validation"] < 0, -np.inf, sc["validation"]), st.labels[va])
                rule = "tau" if vt["f1"] >= vg["f1"] else "topg"
                pred = (sc["test"] >= tau) if rule == "tau" else (mr["test"] >= g)
                yt = y["test"]
                full, uns = metrics(pred, yt), metrics(pred[~seen], yt[~seen])
                row = {"W": W, "train": r["train_mode"], "evaluation": em, "seed": r["seed"], "device": r.get("device", ""), "rule": rule, "tau": tau, "g": g,
                       "validation_f1_tau": vt["f1"], "validation_f1_topg": vg["f1"]}
                row.update({k: full[k] for k in ("precision", "recall", "f1", "fpr", "tp", "fp", "fn", "tn")})
                row.update({f"unseen_{k}": uns[k] for k in ("precision", "recall", "f1", "fpr", "tp", "fp", "fn", "tn")})
                row["seen_normal_fpr"] = float((pred & ~yt & seen).sum() / max(int((~yt & seen).sum()), 1))
                # declared short-session bound: every session shorter than the shortest normal training session is also flagged
                pb = pred | (len_te < l_min)
                fb, ub = metrics(pb, yt), metrics(pb[~seen], yt[~seen])
                row.update({f"bound_{k}": fb[k] for k in ("precision", "recall", "f1", "fpr")})
                row.update({f"unseen_bound_{k}": ub[k] for k in ("precision", "recall", "f1", "fpr")})
                row["short_anomalous_n"] = int((yt & short).sum()); row["short_anomalous_caught"] = int((pred & yt & short).sum())
                row["long_anomalous_n"] = int((yt & ~short).sum()); row["long_anomalous_caught"] = int((pred & yt & ~short).sum())
                row["short_normal_n"] = int((~yt & short).sum()); row["short_normal_alarm"] = int((pred & ~yt & short).sum())
                row["long_normal_n"] = int((~yt & ~short).sum()); row["long_normal_alarm"] = int((pred & ~yt & ~short).sum())
                # sessions shorter than the shortest normal training session and those between that length and W are counted separately
                for ad, m in (("anomalous_below_Lmin", yt & (len_te < l_min)), ("anomalous_Lmin_W", yt & (len_te >= l_min) & short), ("anomalous_above_W", yt & ~short),
                              ("normal_Lmin_W", ~yt & short), ("normal_above_W", ~yt & ~short)):
                    row[f"{ad}_n"] = int(m.sum()); row[f"{ad}_flagged"] = int((pred & m).sum())
                rows.append(row)
    K = pd.DataFrame(rows)
    K.to_csv(out / "window_per_run.csv", index=False)

    def summarise(col_f1: str, col_r: str, col_fpr: str, name: str, col_bound: str = "bound_f1") -> pd.DataFrame:
        res = []
        for W, kw in K.groupby("W"):
            piv = {c: kw[(kw.train == tm) & (kw.evaluation == em)].set_index("seed").sort_index() for c, (tm, em) in CELLS.items()}
            seeds = sorted(set(piv["mm"].index) & set(piv["pp"].index))
            row = {"W": W, "seed_count": len(seeds),
                   "T_W (normal training, L ≤ W)": int((L[tr_n] <= W).sum()),
                   "N_W (normal test, L ≤ W)": int((~y["test"] & (len_te <= W)).sum()),
                   "A_W (anomalous test, L ≤ W)": int((y["test"] & (len_te <= W)).sum())}
            for c in CELLS:
                v = 100 * piv[c].loc[seeds, col_f1].to_numpy()
                row[f"F1 {c} mean"] = v.mean(); row[f"F1 {c} sd"] = v.std(ddof=1) if len(v) > 1 else float("nan")
            for c in ("mm", "pp"):
                row[f"recall {c} mean"] = 100 * piv[c].loc[seeds, col_r].mean(); row[f"FPR {c} mean"] = 100 * piv[c].loc[seeds, col_fpr].mean()
            for lab, (a_, b_) in {"Δpad (pp − mm)": ("pp", "mm"), "mp − mm": ("mp", "mm"), "pp − pm": ("pp", "pm")}.items():
                dlt = 100 * (piv[a_].loc[seeds, col_f1].to_numpy() - piv[b_].loc[seeds, col_f1].to_numpy())
                row[f"{lab} mean"] = dlt.mean()
                if len(dlt) > 1:
                    se = dlt.std(ddof=1) / np.sqrt(len(dlt)); t = stats.t.ppf(0.975, len(dlt) - 1)
                    row[f"{lab} CI lower"] = dlt.mean() - t * se; row[f"{lab} CI upper"] = dlt.mean() + t * se
                    row[f"{lab} p (paired t)"] = float(stats.ttest_rel(piv[a_].loc[seeds, col_f1], piv[b_].loc[seeds, col_f1]).pvalue)
                    row[f"{lab} positive seeds"] = int((dlt > 0).sum())
            # masked pipeline + declared bound, compared with the padding-inclusive pipeline
            vb = 100 * piv["mm"].loc[seeds, col_bound].to_numpy()
            row["F1 mm + bound mean"] = vb.mean(); row["F1 mm + bound sd"] = vb.std(ddof=1) if len(vb) > 1 else float("nan")
            dlt = 100 * piv["pp"].loc[seeds, col_f1].to_numpy() - vb
            row["pp − (mm + bound) mean"] = dlt.mean()
            if len(dlt) > 1:
                se = dlt.std(ddof=1) / np.sqrt(len(dlt)); t = stats.t.ppf(0.975, len(dlt) - 1)
                row["pp − (mm + bound) CI lower"] = dlt.mean() - t * se; row["pp − (mm + bound) CI upper"] = dlt.mean() + t * se
                row["pp − (mm + bound) p (paired t)"] = float(stats.ttest_rel(100 * piv["pp"].loc[seeds, col_f1].to_numpy(), vb).pvalue)
            for c in ("mm", "mp", "pm", "pp"):
                row[f"precision {c} mean"] = 100 * piv[c].loc[seeds, col_f1.replace("f1", "precision")].mean()
                row[f"recall {c} mean"] = 100 * piv[c].loc[seeds, col_r].mean(); row[f"FPR {c} mean"] = 100 * piv[c].loc[seeds, col_fpr].mean()
            res.append(row)
        S = pd.DataFrame(res)
        S.to_csv(out / name, index=False)
        return S

    S = summarise("f1", "recall", "fpr", "window_summary.csv")
    U = summarise("unseen_f1", "unseen_recall", "unseen_fpr", "unseen_summary.csv", "unseen_bound_f1")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
    print("\nWhole test set:\n", S.round(2).T.to_string())
    print("\nUnseen test sessions only:\n", U.round(2).T.to_string())
    grp = K.groupby(["W", "train", "evaluation"])
    by_length = grp[["short_anomalous_n", "short_anomalous_caught", "long_anomalous_n", "long_anomalous_caught", "short_normal_n", "short_normal_alarm", "long_normal_n", "long_normal_alarm"]].mean()
    print("\nBy length group (mean over seeds):\n", by_length.round(1).to_string())
    cols = [c for c in K.columns if c.endswith("_flagged")]
    G = grp[[c[:-8] + "_n" for c in cols] + cols].mean().reset_index()
    for c in cols:
        G[c[:-8] + "_pct"] = 100 * G[c] / G[c[:-8] + "_n"].where(G[c[:-8] + "_n"] > 0)
    G.to_csv(out / "window_length_groups.csv", index=False)
    print(f"\nLength groups (shortest normal training session {l_min} events; share flagged %, mean over seeds):\n",
          G[["W", "train", "evaluation"] + [c[:-8] + "_n" for c in cols] + [c[:-8] + "_pct" for c in cols]].round(2).to_string(index=False))
    print("\nSelected decision rule:\n", grp["rule"].agg(lambda s: ", ".join(f"{k} ×{v}" for k, v in s.value_counts().items())).to_string())
    print("\nFPR on seen normal sessions (%), mean over seeds:\n", (100 * grp["seen_normal_fpr"].mean()).round(3).to_string())
    print("\nF1 (%) per seed, whole test set:\n", (100 * K.pivot_table(index=["W", "train", "evaluation"], columns="seed", values="f1")).round(2).to_string())
    print("\nLength groups per seed (number of flagged sessions), padding-inclusive and masked pipelines:\n",
          K[K.train == K.evaluation].pivot_table(index=["W", "train"], columns="seed", values=cols).round(0).astype(int).T.to_string())
    print(f"\nExact sequence repetition: {100 * (seen & ~y['test']).sum() / (~y['test']).sum():.2f}% of normal test sessions and {100 * (seen & y['test']).sum() / y['test'].sum():.2f}% of anomalous test sessions occur in normal training")


if __name__ == "__main__":
    main()
