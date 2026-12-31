"""Report: centralized baseline, Δpad (2 × 2), decision rule, drift slice, learning curves.

Usage : python scripts/report_centralized.py [--arch standard]
Input : results/centralized/<DATASET>/<arch>_<protocol>_s<seed>.{json,npz}
Output: outputs/tables/centralized_*.csv, outputs/figures/centralized_*.png/.pdf, results/centralized/summary.json

Decisions are recomputed from the stored session scores. In every run two decision rules
(probability threshold τ and Top-g) are tuned on the validation set. The rule with the higher
validation F1 is the selected rule and test results are reported with it. The results of
both rules are also given separately.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fllog.baselines import session_max_rank, unigram_ranks  # noqa: E402
from fllog.config import load_config  # noqa: E402
from fllog.paths import TABLE_DIR, PROCESSED_DIR, RESULTS_DIR, ensure_dirs  # noqa: E402
from fllog.plotting import COLORS, apply_style, plt, save, fmt_int  # noqa: E402
from fllog.train import best_g, best_tau, metrics_at, metrics_tau, pr_auc  # noqa: E402
from fllog.windows import SessionStore  # noqa: E402

T = TABLE_DIR
MODES = ("masked", "padding_included")
MODE_LABEL = {"masked": "Masked", "padding_included": "Padding-inclusive"}
MODE_COL = {"masked": COLORS["blue"], "padding_included": COLORS["red"]}
SPLIT_LABEL = {"validation": "Validation", "test": "Test", "drift": "Drift slice"}
RULE_LABEL = {"tau": "Probability threshold (τ)", "topg": "Top-g"}


def pct(x: float, nd: int = 2) -> str:
    return f"{x:.{nd}f}"


def ms(vals, nd=2, mult=100.0) -> str:
    v = np.asarray(vals, dtype=float) * mult
    return pct(float(v.mean()), nd) + (" ± " + pct(float(v.std()), nd) if len(v) > 1 else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="standard")
    a = ap.parse_args()
    ensure_dirs(); apply_style()
    W = load_config()["data"]["window_size"]
    R: dict = {}
    for d in ("HDFS", "BGL"):
        for f in sorted((RESULTS_DIR / "centralized" / d).glob(f"{a.arch}_*.json")):
            r = json.load(open(f, encoding="utf-8"))
            R.setdefault(d, {}).setdefault(r["train_mode"], {})[r["seed"]] = r
    stores = {d: SessionStore.from_parquet(PROCESSED_DIR / d / "sessions" / "sessions.parquet") for d in R}
    labels = {d: {s: stores[d].labels[stores[d].select(s)] for s in ("validation", "test", "drift") if (stores[d].splits == s).any()} for d in R}
    lengths = {d: {s: stores[d].lengths[stores[d].select(s)] for s in labels[d]} for d in R}
    summary: dict = {}

    # ── recomputation of decisions: DEC[d][tm][seed][em][pol] = {"rule", "g", "tau", "val": {...}, split: {"sel","tau","topg","pr_auc","pred"}}
    DEC: dict = {}
    for d in R:
        for tm in R[d]:
            for seed, r in R[d][tm].items():
                z = np.load(RESULTS_DIR / "centralized" / d / f"{a.arch}_{tm}_s{seed}.npz")
                for em in MODES:
                    for pol in ("alarm", "mask"):
                        mr = {s: z[f"{em}__{s}__{pol}"].astype(np.int64) for s in labels[d]}
                        sc = {s: z[f"{em}__{s}__{pol}__score"].astype(np.float64) for s in labels[d]}
                        g, vg = best_g(mr["validation"], labels[d]["validation"], r["vocab"] - 2)
                        tau, vt = best_tau(np.where(sc["validation"] < 0, -np.inf, sc["validation"]), labels[d]["validation"])
                        rule = "tau" if vt["f1"] >= vg["f1"] else "topg"
                        cell = {"rule": rule, "g": g, "tau": tau, "val_f1": {"tau": vt["f1"], "topg": vg["f1"]}}
                        for s in labels[d]:
                            mt, mg = metrics_tau(sc[s], labels[d][s], tau), metrics_at(mr[s], labels[d][s], g)
                            pred = (sc[s] >= tau) if rule == "tau" else (mr[s] >= g)
                            score_for_auc = sc[s] if rule == "tau" else mr[s].astype(float)
                            cell[s] = {"sel": mt if rule == "tau" else mg, "tau": mt, "topg": mg, "pr_auc": pr_auc(score_for_auc, labels[d][s]), "pred": pred,
                                       "unscored_anom": int(((mr[s] < 0) & (labels[d][s] == 1)).sum())}
                        DEC.setdefault(d, {}).setdefault(tm, {}).setdefault(seed, {}).setdefault(em, {})[pol] = cell

    def cells(d, tm, em, split, pol="alarm", key="sel"):
        return [DEC[d][tm][s][em][pol][split][key] for s in sorted(DEC[d][tm])]

    def rules(d, tm, em, pol="alarm"):
        rs = [DEC[d][tm][s][em][pol]["rule"] for s in sorted(DEC[d][tm])]
        return ", ".join(f"{RULE_LABEL[k]} ×{rs.count(k)}" for k in ("tau", "topg") if rs.count(k))

    # ── frequency (unigram) reference
    uni: dict = {}
    for d in R:
        st = stores[d]
        V = next(iter(R[d]["masked"].values()))["vocab"]
        rk = unigram_ranks(st, st.select("train", normal_only=True), V)
        g, _ = best_g(session_max_rank(st, st.select("validation"), rk), labels[d]["validation"], V - 2)
        uni[d] = {"g": g}
        for s in labels[d]:
            uni[d][s] = metrics_at(session_max_rank(st, st.select(s), rk), labels[d][s], g)
    summary["frequency_rule"] = {d: {k: (v if k == "g" else {kk: v[kk] for kk in ("precision", "recall", "f1", "fpr")}) for k, v in uni[d].items()} for d in uni}

    # ── 1. Main result table
    rows = []
    for d in R:
        for split in [s for s in ("test", "drift") if s in labels[d]]:
            for mode in MODES:
                if mode not in R[d]:
                    continue
                c = cells(d, mode, mode, split)
                rows.append([d, SPLIT_LABEL[split], "LSTM · " + MODE_LABEL[mode], len(c), ms([x["precision"] for x in c]), ms([x["recall"] for x in c]), ms([x["f1"] for x in c]),
                             ms([x["fpr"] for x in c]), ms(cells(d, mode, mode, split, key="pr_auc")), rules(d, mode, mode),
                             ms([x["f1"] for x in cells(d, mode, mode, split, key="tau")]), ms([x["f1"] for x in cells(d, mode, mode, split, key="topg")])])
                summary.setdefault(d, {}).setdefault(split, {})[mode] = {k: float(np.mean([x[k] for x in c])) for k in ("precision", "recall", "f1", "fpr")}
                summary[d][split][mode]["f1_std"] = float(np.std([x["f1"] for x in c]))
            m = uni[d][split]
            rows.append([d, SPLIT_LABEL[split], "Frequency rule (reference)", 1, pct(100 * m["precision"]), pct(100 * m["recall"]), pct(100 * m["f1"]), pct(100 * m["fpr"]), "n/a",
                         f"frequency rank of the rarest event ≥ {uni[d]['g']}", "n/a", "n/a"])
    pd.DataFrame(rows, columns=["Dataset", "Split", "Method and protocol", "Seeds", "Precision (%)", "Recall (%)", "F1 (%)", "FPR (%)", "PR-AUC (%)", "Decision rule selected on validation",
                                "F1 (%), threshold rule", "F1 (%), Top-g rule"]).to_csv(T / "centralized_baseline_results.csv", index=False)

    # ── 2. Δpad
    rows = []
    for d in R:
        if not all(m in R[d] for m in MODES):
            continue
        seeds = sorted(set(DEC[d]["masked"]) & set(DEC[d]["padding_included"]))
        f = lambda tm, em, k="f1", key="sel": np.array([DEC[d][tm][s][em]["alarm"]["test"][key][k] for s in seeds])
        pp, mm, mp, pm = f("padding_included", "padding_included"), f("masked", "masked"), f("masked", "padding_included"), f("padding_included", "masked")
        rows.append([d, "F1: padding-inclusive pipeline − masked pipeline (Δpad)", ms(pp), ms(mm), ms(pp - mm, 2)])
        rows.append([d, "F1: same model (trained masked), two evaluation protocols", ms(mp), ms(mm), ms(mp - mm, 2)])
        rows.append([d, "F1: same model (trained padding-inclusive), two evaluation protocols", ms(pp), ms(pm), ms(pp - pm, 2)])
        for k, name in (("recall", "Recall"), ("precision", "Precision"), ("fpr", "FPR")):
            x, y = f("padding_included", "padding_included", k), f("masked", "masked", k)
            rows.append([d, f"{name}: padding-inclusive pipeline − masked pipeline", ms(x), ms(y), ms(x - y, 2)])
        for key, name in (("tau", "threshold rule only"), ("topg", "Top-g rule only")):
            x, y = f("padding_included", "padding_included", "f1", key), f("masked", "masked", "f1", key)
            rows.append([d, f"F1, {name}", ms(x), ms(y), ms(x - y, 2)])
        from scipy.stats import binomtest, ttest_rel, wilcoxon
        try:
            pval = float(wilcoxon(pp, mm).pvalue)
        except ValueError:
            pval = float("nan")
        tp_ = float(ttest_rel(pp, mm).pvalue)
        # McNemar (per seed): disagreement of the two pipelines on the same test sessions
        lab = labels[d]["test"] == 1
        mc = []
        for sd in seeds:
            okp = DEC[d]["padding_included"][sd]["padding_included"]["alarm"]["test"]["pred"] == lab
            okm = DEC[d]["masked"][sd]["masked"]["alarm"]["test"]["pred"] == lab
            b, c = int((okp & ~okm).sum()), int((~okp & okm).sum())
            mc.append((b, c, float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0))
        rows.append([d, "Statistic: paired t-test p value (5 seeds)", "", "", pct(tp_, 6)])
        rows.append([d, "Statistic: Wilcoxon signed-rank test p value (smallest possible value with 5 seeds is 0.0625)", "", "", pct(pval, 4)])
        rows.append([d, "Statistic: McNemar, sessions that only the padding-inclusive / only the masked pipeline classifies correctly (mean over seeds)",
                     pct(float(np.mean([x[0] for x in mc])), 0), pct(float(np.mean([x[1] for x in mc])), 0), "largest p = " + f"{max(x[2] for x in mc):.1e}"])
        summary[d]["delta_pad"] = {"mean": float((pp - mm).mean()), "std": float((pp - mm).std()), "seed": [float(x) for x in (pp - mm)], "wilcoxon_p": pval, "ttest_p": tp_,
                                   "mcnemar": [{"only_padding_correct": x[0], "only_masked_correct": x[1], "p": x[2]} for x in mc],
                                   "positive_in_all_seeds": bool((pp - mm > 0).all()), "same_model_masked": float((mp - mm).mean()), "same_model_padding": float((pp - pm).mean()),
                                   "recall_diff": float((f("padding_included", "padding_included", "recall") - f("masked", "masked", "recall")).mean())}
    pd.DataFrame(rows, columns=["Dataset", "Comparison (test)", "Padding-inclusive (%)", "Masked (%)", "Difference (points)"]).to_csv(T / "centralized_delta_pad.csv", index=False)

    # ── 3. 2 × 2
    rows = []
    for d in R:
        for tm in MODES:
            for em in MODES:
                if tm not in R[d]:
                    continue
                c = cells(d, tm, em, "test")
                rows.append([d, MODE_LABEL[tm], MODE_LABEL[em], ms([x["precision"] for x in c]), ms([x["recall"] for x in c]), ms([x["f1"] for x in c]), ms([x["fpr"] for x in c]), rules(d, tm, em)])
    pd.DataFrame(rows, columns=["Dataset", "Training protocol", "Evaluation protocol", "Precision (%)", "Recall (%)", "F1 (%)", "FPR (%)", "Selected decision rule"]).to_csv(T / "centralized_protocol_2x2.csv", index=False)

    # ── 4. Decision rule comparison
    rows = []
    for d in R:
        for mode in MODES:
            if mode not in R[d]:
                continue
            seeds = sorted(DEC[d][mode])
            for key in ("tau", "topg"):
                vf = [DEC[d][mode][s][mode]["alarm"]["val_f1"][key] for s in seeds]
                tf = [x["f1"] for x in cells(d, mode, mode, "test", key=key)]
                par = [DEC[d][mode][s][mode]["alarm"]["tau" if key == "tau" else "g"] for s in seeds]
                rows.append([d, MODE_LABEL[mode], RULE_LABEL[key], ms(vf), ms(tf), ", ".join(pct(p, 2) if key == "tau" else str(p) for p in par),
                             sum(DEC[d][mode][s][mode]["alarm"]["rule"] == key for s in seeds)])
        rows.append([d, "n/a", "Frequency rule (reference)", pct(100 * uni[d]["validation"]["f1"]), pct(100 * uni[d]["test"]["f1"]), str(uni[d]["g"]), "n/a"])
    pd.DataFrame(rows, columns=["Dataset", "Protocol", "Decision rule", "Validation F1 (%)", "Test F1 (%)", "Selected parameter (per seed)", "Seeds in which it was selected"]).to_csv(T / "centralized_decision_rule.csv", index=False)

    # ── 5. UNK policy (BGL)
    if "BGL" in R and "masked" in R["BGL"]:
        rows = []
        for split in ("test", "drift"):
            for pol, name in (("alarm", "Alarm (UNK target is anomalous)"), ("mask", "Mask (UNK target is excluded from the decision)")):
                c = cells("BGL", "masked", "masked", split, pol)
                rows.append([SPLIT_LABEL[split], name, ms([x["precision"] for x in c]), ms([x["recall"] for x in c]), ms([x["f1"] for x in c]), ms([x["fpr"] for x in c]),
                             fmt_int(np.mean(cells("BGL", "masked", "masked", split, pol, key="unscored_anom")))])
                summary["BGL"].setdefault("unk_policy", {}).setdefault(split, {})[pol] = {k: float(np.mean([x[k] for x in c])) for k in ("precision", "recall", "f1", "fpr")}
            m = uni["BGL"][split]
            rows.append([SPLIT_LABEL[split], "Frequency rule (reference)", pct(100 * m["precision"]), pct(100 * m["recall"]), pct(100 * m["f1"]), pct(100 * m["fpr"]), "0"])
        pd.DataFrame(rows, columns=["Split", "UNK policy (masked protocol)", "Precision (%)", "Recall (%)", "F1 (%)", "FPR (%)", "Unscored anomalous sessions"]).to_csv(T / "centralized_bgl_unk_policy.csv", index=False)

    # ── 6. Parameters and training summary
    rows, rows_t = [], []
    reference = {"HDFS": ("HDFS-standard", 241074, 50), "BGL": ("BGL-standard", 308624, 400)}
    for d in R:
        r0 = next(iter(R[d]["masked"].values()))
        p = r0["params"]
        rows.append([d, r0["vocab"], f"{r0['E']} / {r0['H']}", fmt_int(p["embedding"]), fmt_int(p["lstm"]), fmt_int(p["head"]), fmt_int(p["total"]), pct(p["total"] * 4 / 2**20, 2),
                     pct(100 * p["head"] / p["total"], 1) + "%", pct(100 * (p["head"] + p["embedding"]) / p["total"], 1) + "%", f"{reference[d][0]}: {fmt_int(reference[d][1])} (|V| = {reference[d][2]})"])
        for mode in MODES:
            if mode not in R[d]:
                continue
            rs = [r for _, r in sorted(R[d][mode].items())]
            rows_t.append([d, MODE_LABEL[mode], len(rs), fmt_int(rs[0]["n_train_samples"]), ms([r["train"]["samples_seen"] / 1e6 for r in rs], 2, 1.0),
                           ms([r["train"]["selected_at_samples"] / 1e6 for r in rs], 2, 1.0), ms([r["eval"][mode]["splits"]["test"]["top1"] for r in rs]),
                           ms([r["train"]["seconds"] / 60 for r in rs], 1, 1.0), rs[0]["device"]])
    pd.DataFrame(rows, columns=["Dataset", "Vocabulary |V|", "E / H", "Embedding", "LSTM", "Head", "Total parameters", "Model (MB, float32)", "Head share", "Head + embedding share", "Reference count"]
                 ).to_csv(T / "centralized_model_parameters.csv", index=False)
    pd.DataFrame(rows_t, columns=["Dataset", "Training protocol", "Seeds", "Training samples (total)", "Training budget (million samples)", "Selected checkpoint (million samples)",
                                  "Test top-1 accuracy (%)", "Training time (min)", "Device"]).to_csv(T / "centralized_training_summary.csv", index=False)

    # ── 7. Short and long sessions (mechanism)
    rows, mech = [], {}
    for d in R:
        if not all(m in R[d] for m in MODES):
            continue
        L, lab = lengths[d]["test"], labels[d]["test"]
        groups = [("Short anomalous (L ≤ 10)", (lab == 1) & (L <= W)), ("Long anomalous (L > 10)", (lab == 1) & (L > W)),
                  ("Short normal (L ≤ 10)", (lab == 0) & (L <= W)), ("Long normal (L > 10)", (lab == 0) & (L > W))]
        for name, m in groups:
            vals = {mode: [float(p[m].mean()) for p in cells(d, mode, mode, "test", key="pred")] if m.any() else None for mode in MODES}
            rows.append([d, name, fmt_int(m.sum()), ms(vals["masked"]) if m.any() else "n/a", ms(vals["padding_included"]) if m.any() else "n/a"])
            mech.setdefault(d, {})[name] = {k: (float(np.mean(v)) if v is not None else None) for k, v in vals.items()}
            mech[d][name]["n"] = int(m.sum())
    pd.DataFrame(rows, columns=["Dataset", "Session group (test)", "Sessions", "Share flagged anomalous, masked (%)", "Share flagged anomalous, padding-inclusive (%)"]).to_csv(T / "centralized_short_long_sessions.csv", index=False)
    summary["mechanism"] = mech

    # ── Figure 1: padding-inclusive and masked F1
    ds = [d for d in R if all(m in R[d] for m in MODES)]
    if ds:
        fig, ax = plt.subplots(figsize=(6.8, 4.0))
        xs = np.arange(len(ds))
        for i, mode in enumerate(MODES):
            vals = [[x["f1"] * 100 for x in cells(d, mode, mode, "test")] for d in ds]
            mu, sd = [np.mean(v) for v in vals], [np.std(v) for v in vals]
            bars = ax.bar(xs + (i - 0.5) * 0.38, mu, 0.38, yerr=sd, color=MODE_COL[mode], label=MODE_LABEL[mode], capsize=3, error_kw={"lw": 1})
            for b, m_, s_ in zip(bars, mu, sd):
                ax.text(b.get_x() + b.get_width() / 2, m_ + s_ + 1.0, pct(m_, 1), ha="center", fontsize=9)
        for j, d in enumerate(ds):
            dp = summary[d]["delta_pad"]["mean"] * 100
            ax.text(j, 6, f"Δpad = {'+' if dp >= 0 else '−'}{pct(abs(dp), 1)} points", ha="center", fontsize=9.5, fontweight="bold", color="white",
                    bbox=dict(boxstyle="round,pad=0.25", fc="#333", ec="none"))
        ax.set_xticks(xs); ax.set_xticklabels(ds)
        ax.set_ylabel("Session-level F1 (%), test"); ax.set_ylim(0, 112)
        ax.legend(loc="upper center", ncol=2)
        ax.set_title("The padding-inclusive protocol reports a higher F1 on the same model and data")
        save(fig, "centralized_padding_inclusive_vs_masked_f1")

    # ── Figure 2: loss curves
    fig, axes = plt.subplots(1, len(R), figsize=(4.8 * len(R), 3.7), squeeze=False)
    for ax, d in zip(axes[0], R):
        for mode in MODES:
            if mode not in R[d]:
                continue
            lg = R[d][mode][min(R[d][mode])]["log"]
            x = np.array(lg["samples"]) / 1e6
            ax.plot(x, lg["train_loss"], color=MODE_COL[mode], ls="--", lw=1.3, label=f"{MODE_LABEL[mode]} · training")
            ax.plot(x, lg["val_loss"], color=MODE_COL[mode], marker="o", ms=3, label=f"{MODE_LABEL[mode]} · validation")
        ax.set_title(d); ax.set_xlabel("Training samples seen (million)"); ax.set_yscale("log")
    axes[0][0].set_ylabel("Cross-entropy loss (log scale)")
    axes[0][-1].legend(fontsize=8)
    fig.suptitle("Training and validation loss (seed 0)", fontsize=10.5, y=1.0)
    save(fig, "centralized_loss_curves")

    # ── Figure 3: decision rule and amount of training
    fig, axes = plt.subplots(1, len(R), figsize=(4.8 * len(R), 3.8), squeeze=False)
    for ax, d in zip(axes[0], R):
        runs = [r for _, r in sorted(R[d]["masked"].items())]
        x = np.array(runs[0]["log"]["samples"]) / 1e6
        for key, name, col, ls in (("val_f1_tau", "Probability threshold (τ)", COLORS["blue"], "-"), ("val_f1_topg", "Top-g (g ≤ 50)", COLORS["orange"], "--")):
            Y = np.array([r["log"][key] for r in runs]) * 100
            ax.plot(x, Y.mean(axis=0), color=col, ls=ls, marker="o", ms=3, label=name)
            ax.fill_between(x, Y.min(axis=0), Y.max(axis=0), color=col, alpha=0.15, lw=0)
        ax.axhline(100 * uni[d]["validation"]["f1"], color="#555", lw=0.9, ls=":")
        ax.text(x[-1], 100 * uni[d]["validation"]["f1"] + 0.6, "frequency rule", ha="right", fontsize=8, color="#555")
        ax.set_title(d); ax.set_xlabel("Training samples seen (million)")
    axes[0][0].set_ylabel("Validation F1 (%), masked protocol")
    axes[0][0].legend(fontsize=8.5, loc="lower left")
    fig.suptitle("The decision rule depends on the dataset: the probability threshold is better on HDFS, Top-g on BGL (band: range across seeds)", fontsize=10, y=1.0)
    save(fig, "centralized_decision_rule_and_training_amount")

    # ── Figure 4: sensitivity to g
    fig, axes = plt.subplots(1, len(R), figsize=(4.8 * len(R), 3.8), squeeze=False)
    for ax, d in zip(axes[0], R):
        for mode in MODES:
            if mode not in R[d]:
                continue
            seed = min(R[d][mode]); r = R[d][mode][seed]
            mr = np.load(RESULTS_DIR / "centralized" / d / f"{a.arch}_{mode}_s{seed}.npz")[f"{mode}__test__alarm"].astype(np.int64)
            gs = np.arange(1, r["vocab"] - 1)
            ax.plot(gs, [metrics_at(mr, labels[d]["test"], int(g))["f1"] * 100 for g in gs], color=MODE_COL[mode], label=MODE_LABEL[mode])
            ax.axvline(DEC[d][mode][seed][mode]["alarm"]["g"], color=MODE_COL[mode], lw=0.8, ls=":")
        ax.axhline(100 * uni[d]["test"]["f1"], color="#555", lw=0.9, ls="--")
        ax.text(gs[-1], 100 * uni[d]["test"]["f1"] + 1, "frequency rule", ha="right", fontsize=8, color="#555")
        ax.set_title(d); ax.set_xlabel("g (number of candidates)")
        if r["vocab"] > 100:
            ax.set_xscale("log")
    axes[0][0].set_ylabel("Test F1 (%)")
    axes[0][-1].legend(fontsize=8.5, loc="lower center")
    fig.suptitle("Sensitivity of the Top-g rule to g (dotted line: g selected on validation; seed 0)", fontsize=10.5, y=1.0)
    save(fig, "centralized_g_sensitivity")

    # ── Figure 5: mechanism
    if mech:
        dsm = list(mech)
        fig, axes = plt.subplots(1, len(dsm), figsize=(5.0 * len(dsm), 3.9), squeeze=False)
        for ax, d in zip(axes[0], dsm):
            names = [n for n in mech[d] if mech[d][n]["masked"] is not None]
            xs = np.arange(len(names))
            for i, mode in enumerate(MODES):
                ys = [100 * mech[d][n][mode] for n in names]
                bars = ax.bar(xs + (i - 0.5) * 0.38, ys, 0.38, color=MODE_COL[mode], label=MODE_LABEL[mode])
                for b, y in zip(bars, ys):
                    ax.text(b.get_x() + b.get_width() / 2, y + 1.5, pct(y, 1), ha="center", fontsize=8)
            ax.set_xticks(xs)
            ax.set_xticklabels([n.replace(" (", "\n(") + f"\nn = {fmt_int(mech[d][n]['n'])}" for n in names], fontsize=8)
            ax.set_title(d); ax.set_ylim(0, 114)
        axes[0][0].set_ylabel("Share of sessions flagged anomalous (%), test")
        axes[0][0].legend(fontsize=8.5, loc="upper right")
        fig.suptitle("The padding effect comes from short sessions: the protocols differ only on them", fontsize=10.5, y=1.0)
        save(fig, "centralized_short_long_sessions")

    summary["decision_rule"] = {d: {m: rules(d, m, m) for m in MODES if m in R[d]} for d in R}
    json.dump(summary, open(RESULTS_DIR / "centralized" / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    for name in ("centralized_baseline_results", "centralized_delta_pad", "centralized_protocol_2x2", "centralized_decision_rule", "centralized_short_long_sessions", "centralized_bgl_unk_policy", "centralized_training_summary"):
        f = T / f"{name}.csv"
        if f.exists():
            print("==", name); print(open(f, encoding="utf-8").read())


if __name__ == "__main__":
    main()
