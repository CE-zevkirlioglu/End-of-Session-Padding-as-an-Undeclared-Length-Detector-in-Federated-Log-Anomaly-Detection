"""Summary tables of the federated protocol study (from the output of report_federated_protocols.py).

Usage : python scripts/summarize_federated_protocols.py --tables DIR
Output: protocols_delta_pad.csv, protocols_2x2.csv, protocols_short_long.csv, protocols_declared_channel.csv,
        protocols_method_differences.csv, protocols_per_client.csv, protocols_per_client_summary.csv, protocols_rule.csv,
        protocols_reproduction.csv, protocols_numbers.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SC = {"iid": "IID", "dir0.1": "Dir(α = 0.1)", "natural": "Natural"}
MT = {"centralized": "Centralized", "head_sharing-r6": "Head sharing", "fedavg-r6": "FedAvg, 6 rounds", "fedavg-r50": "FedAvg, 50 rounds", "local-r6": "Local only", "rule": "Simple rule"}
DZ = {"plain": "Plain, client threshold", "plain-shared": "Plain, shared threshold", "calibrated": "Calibrated arrangement"}
SETS = [("HDFS", "iid"), ("HDFS", "dir0.1"), ("BGL", "iid"), ("BGL", "dir0.1"), ("BGL", "natural")]
METHODS = ["head_sharing-r6", "fedavg-r6", "fedavg-r50", "local-r6"]
# centralized study (5 seeds)
CENTRALIZED = {"HDFS": {"mm": (85.40, 0.47), "pp": (94.56, 0.87), "d": (9.16, 0.73), "p": 0.000015, "mp": 94.90},
           "BGL": {"mm": (88.57, 0.30), "pp": (88.62, 0.68), "d": (0.05, 0.86), "p": 0.92, "mp": 58.2}}


def num(x: float, nd: int = 2) -> str:
    return f"{x:.{nd}f}"


def pm(v, nd: int = 2) -> str:
    v = np.asarray(v, dtype=float)
    return f"{num(v.mean(), nd)} ± {num(v.std(), nd)}" if len(v) else ""


def spm(v, nd: int = 2) -> str:
    v = np.asarray(v, dtype=float)
    return ("+" if v.mean() >= 0 else "−") + f"{num(abs(v.mean()), nd)} ± {num(v.std(), nd)}"


def ptxt(p: float) -> str:
    if not np.isfinite(p):
        return "—"
    return "< 0.001" if p < 0.001 else num(p, 3)


def tt(a, b=None) -> float:
    a = np.asarray(a, dtype=float)
    d = a if b is None else a - np.asarray(b, dtype=float)
    if len(d) < 2 or d.std() == 0:
        return float("nan")
    return float(stats.ttest_1samp(d, 0.0).pvalue)


def wil(d) -> float:
    d = np.asarray(d, dtype=float)
    if len(d) < 2 or (d == 0).all():
        return float("nan")
    try:
        return float(stats.wilcoxon(d).pvalue)
    except ValueError:
        return float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", required=True)
    a = ap.parse_args()
    T = Path(a.tables)
    R = pd.read_csv(T / "protocols_per_run.csv")
    R["f1"] *= 100; R["precision"] *= 100; R["recall"] *= 100; R["fpr"] *= 100; R["worst"] *= 100
    MC = pd.read_csv(T / "protocols_mcnemar.csv")
    N = {}

    def cell(d, sc, m, c, dz, col="f1"):
        x = R[(R.d == d) & (R.sc == sc) & (R.method == m) & (R.cell == c) & (R.arrangement == dz)].sort_values("seed")
        return x.set_index("seed")[col]

    # 1) Δpad
    rows = []
    for d, sc in SETS:
        for dz in DZ:
            for m in METHODS:
                mm, pp = cell(d, sc, m, "mm", dz), cell(d, sc, m, "pp", dz)
                idx = mm.index.intersection(pp.index)
                if len(idx) == 0:
                    continue
                dlt = (pp[idx] - mm[idx]).to_numpy()
                mc = MC[(MC.d == d) & (MC.sc == sc) & (MC.method == m) & (MC.arrangement == dz)]
                rec = (cell(d, sc, m, "pp", dz, "recall")[idx] - cell(d, sc, m, "mm", dz, "recall")[idx]).to_numpy()
                pre = (cell(d, sc, m, "pp", dz, "precision")[idx] - cell(d, sc, m, "mm", dz, "precision")[idx]).to_numpy()
                wk = (cell(d, sc, m, "pp", dz, "worst")[idx] - cell(d, sc, m, "mm", dz, "worst")[idx]).to_numpy()
                rows.append({"Dataset": d, "Scenario": SC[sc], "Arrangement": DZ[dz], "Method": MT[m], "Seeds": len(idx), "Masked F1 (%)": pm(mm[idx]), "Padding-inclusive F1 (%)": pm(pp[idx]),
                             "Δpad (points)": spm(dlt), "Positive seeds": f"{int((dlt > 0).sum())} / {len(dlt)}", "Paired t-test p": ptxt(tt(dlt)), "Wilcoxon p": ptxt(wil(dlt)),
                             "Runs with McNemar p < 0.05": f"{int((mc.mc_p < 0.05).sum())} / {len(mc)}", "Δ recall (points)": spm(rec), "Δ precision (points)": spm(pre),
                             "Δ worst-client F1 (points)": spm(wk)})
                N[f"{d}|{sc}|{m}|{dz}"] = {"mm": pm(mm[idx]), "pp": pm(pp[idx]), "d": spm(dlt), "p": ptxt(tt(dlt)), "dm": float(dlt.mean()), "pv": tt(dlt), "pos": int((dlt > 0).sum()), "n": len(dlt)}
    pd.DataFrame(rows).to_csv(T / "protocols_delta_pad.csv", index=False)

    # 2) 2 × 2
    rows = []
    for d, sc in SETS:
        for dz in ("plain", "calibrated"):
            for m in METHODS:
                r = {"Dataset": d, "Scenario": SC[sc], "Arrangement": DZ[dz], "Method": MT[m]}
                for c, lab in (("mm", "Masked training, masked evaluation"), ("mp", "Masked training, padding-inclusive evaluation"),
                               ("pm", "Padding-inclusive training, masked evaluation"), ("pp", "Padding-inclusive training, padding-inclusive evaluation")):
                    v = cell(d, sc, m, c, dz)
                    r[lab + " F1 (%)"] = pm(v) if len(v) else "not measured"
                    if len(v):
                        N[f"2x2|{d}|{sc}|{m}|{dz}|{c}"] = pm(v)
                rows.append(r)
    pd.DataFrame(rows).to_csv(T / "protocols_2x2.csv", index=False)

    # 3) short and long sessions
    K = pd.read_csv(T / "protocols_short_long_raw.csv")
    K = K[K.arrangement == "plain"]
    rows = []
    for d, sc in SETS:
        for m in METHODS:
            for c in ("mm", "pp"):
                x = K[(K.d == d) & (K.sc == sc) & (K.method == m) & (K.cell == c)]
                if not len(x):
                    continue
                r = {"Dataset": d, "Scenario": SC[sc], "Method": MT[m], "Protocol": "Masked" if c == "mm" else "Padding-inclusive"}
                for g, gl in (("short", "Short (L ≤ 10)"), ("long", "Long")):
                    y = x[x.group == g]
                    ay, an = y.anomalous_caught.sum(), y.anomalous.sum()
                    na, nn = y.normal_alarm.sum(), y.normal.sum()
                    r[f"{gl} anomalous sessions (per run)"] = int(round(an / max(len(y), 1)))
                    r[f"{gl} anomalous: caught (%)"] = num(100 * ay / an) if an else "—"
                    r[f"{gl} normal sessions (per run)"] = int(round(nn / max(len(y), 1)))
                    r[f"{gl} normal: false alarms (%)"] = num(100 * na / nn) if nn else "—"
                    N[f"sl|{d}|{sc}|{m}|{c}|{g}"] = {"caught": (100 * ay / an if an else None), "fa": (100 * na / nn if nn else None), "an": int(round(an / max(len(y), 1))), "nn": int(round(nn / max(len(y), 1)))}
                rows.append(r)
    pd.DataFrame(rows).to_csv(T / "protocols_short_long.csv", index=False)

    # 4) declared channel: masked + calibrated + short-session bound versus padding-inclusive
    rows = []
    for d, sc in SETS:
        for m in METHODS:
            mm_short, mp_, pe, pp_cal = cell(d, sc, m, "mm", "calibrated+short"), cell(d, sc, m, "mm", "calibrated"), cell(d, sc, m, "pp", "plain"), cell(d, sc, m, "pp", "calibrated")
            idx = mm_short.index.intersection(pp_cal.index)
            if len(idx) == 0:
                continue
            f = (pp_cal[idx] - mm_short[idx]).to_numpy()
            rows.append({"Dataset": d, "Scenario": SC[sc], "Method": MT[m], "Masked + calibrated F1 (%)": pm(mp_[idx]), "Masked + calibrated + short-session bound F1 (%)": pm(mm_short[idx]),
                         "Padding-inclusive, plain F1 (%)": pm(pe[idx]), "Padding-inclusive + calibrated F1 (%)": pm(pp_cal[idx]),
                         "Padding-inclusive + calibrated − masked + calibrated + short (points)": spm(f), "Paired t-test p": ptxt(tt(f))})
            N[f"dc|{d}|{sc}|{m}"] = {"mm_short": pm(mm_short[idx]), "pp_cal": pm(pp_cal[idx]), "f": spm(f), "p": ptxt(tt(f)), "fm": float(f.mean())}
    pd.DataFrame(rows).to_csv(T / "protocols_declared_channel.csv", index=False)

    # 5) method differences under the two protocols
    rows = []
    for d, sc in SETS:
        for dz in ("plain", "calibrated"):
            for o in METHODS[1:]:
                v = {c: (cell(d, sc, "head_sharing-r6", c, dz), cell(d, sc, o, c, dz)) for c in ("mm", "pp")}
                idx = v["mm"][0].index.intersection(v["mm"][1].index).intersection(v["pp"][0].index).intersection(v["pp"][1].index)
                if len(idx) == 0:
                    continue
                dm = (v["mm"][0][idx] - v["mm"][1][idx]).to_numpy()
                dp = (v["pp"][0][idx] - v["pp"][1][idx]).to_numpy()
                rows.append({"Dataset": d, "Scenario": SC[sc], "Arrangement": DZ[dz], "Comparison": f"Head sharing − {MT[o]}", "Difference under the masked protocol (points)": spm(dm), "p (masked)": ptxt(tt(dm)),
                             "Difference under the padding-inclusive protocol (points)": spm(dp), "p (padding-inclusive)": ptxt(tt(dp)), "Difference of differences (points)": spm(dp - dm), "p (difference of differences)": ptxt(tt(dp - dm))})
                N[f"md|{d}|{sc}|{o}|{dz}"] = {"dm": float(dm.mean()), "pm": tt(dm), "dp": float(dp.mean()), "pp": tt(dp), "dd": float((dp - dm).mean()), "pdd": tt(dp - dm)}
    pd.DataFrame(rows).to_csv(T / "protocols_method_differences.csv", index=False)

    # 6) per client
    I = pd.read_csv(T / "protocols_per_client_raw.csv")
    I = I[I.cell.isin(["mm", "pp"])]
    key = ["d", "sc", "method", "seed", "client"]
    a_, b_ = I[I.cell == "mm"].set_index(key), I[I.cell == "pp"].set_index(key)
    J = b_[["f1", "test_sessions", "test_anomalous", "short_normal", "short_anomalous", "short_normal_alarm", "short_anomalous_caught", "pad_target_train", "train_sample_count", "fp", "fn", "tp"]].join(
        a_[["f1", "short_normal_alarm", "short_anomalous_caught", "fp", "fn", "tp"]], rsuffix="_mm", how="inner").reset_index()
    J["delta_f1"] = 100 * (J.f1 - J.f1_mm)
    J.to_csv(T / "protocols_per_client.csv", index=False)
    rows = []
    for d, sc in SETS:
        for m in METHODS:
            x = J[(J.d == d) & (J.sc == sc) & (J.method == m)]
            if not len(x):
                continue
            for lab, y in (("No training samples with PAD target", x[x.pad_target_train == 0]), ("Has training samples with PAD target", x[x.pad_target_train > 0])):
                if not len(y):
                    continue
                z = y[y.test_anomalous > 0]
                rows.append({"Dataset": d, "Scenario": SC[sc], "Method": MT[m], "Client group": lab, "Client × seed": len(y),
                             "Short normal test sessions": int(y.short_normal.sum()), "False alarms, masked (%)": num(100 * y.short_normal_alarm_mm.sum() / y.short_normal.sum()) if y.short_normal.sum() else "—",
                             "False alarms, padding-inclusive (%)": num(100 * y.short_normal_alarm.sum() / y.short_normal.sum()) if y.short_normal.sum() else "—",
                             "Short anomalous test sessions": int(y.short_anomalous.sum()), "Caught, masked (%)": num(100 * y.short_anomalous_caught_mm.sum() / y.short_anomalous.sum()) if y.short_anomalous.sum() else "—",
                             "Caught, padding-inclusive (%)": num(100 * y.short_anomalous_caught.sum() / y.short_anomalous.sum()) if y.short_anomalous.sum() else "—",
                             "Mean client Δpad (points)": (spm(z.delta_f1) if len(z) else "—"), "Client Δpad min / max": (f"{num(z.delta_f1.min())} / {num(z.delta_f1.max())}" if len(z) else "—")})
                N[f"cl|{d}|{sc}|{m}|{'none' if 'none' in lab else 'var'}"] = {"n": len(y), "sn": int(y.short_normal.sum()), "fa_mm": (100 * y.short_normal_alarm_mm.sum() / y.short_normal.sum() if y.short_normal.sum() else None),
                                                                           "fa_pp": (100 * y.short_normal_alarm.sum() / y.short_normal.sum() if y.short_normal.sum() else None),
                                                                           "d": (float(z.delta_f1.mean()) if len(z) else None)}
    pd.DataFrame(rows).to_csv(T / "protocols_per_client_summary.csv", index=False)

    # 7) simple rule
    if (T / "protocols_rule_raw.csv").exists():
        Q = pd.read_csv(T / "protocols_rule_raw.csv")
        Q["f1"] *= 100
        rows = []
        for d, sc in SETS:
            x = Q[(Q.d == d) & (Q.sc == sc)]
            if not len(x):
                continue
            r = {"Dataset": d, "Scenario": SC[sc], "Partition": x.seed.nunique()}
            for prot in ("masked", "padding-inclusive", "masked + short-session bound"):
                r[f"Simple rule, {prot} F1 (%)"] = pm(x[x.protocol == prot].f1)
                N[f"rule|{d}|{sc}|{prot}"] = pm(x[x.protocol == prot].f1)
            dlt = x[x.protocol == "padding-inclusive"].sort_values("seed").f1.to_numpy() - x[x.protocol == "masked"].sort_values("seed").f1.to_numpy()
            r["Δpad (points)"] = spm(dlt)
            r["Short normal sessions in training"] = int(x.short_normal_in_train.iloc[0])
            N[f"rule|{d}|{sc}|d"] = spm(dlt)
            rows.append(r)
        pd.DataFrame(rows).to_csv(T / "protocols_rule.csv", index=False)

    # 8) reproducibility
    Y = pd.read_csv(T / "protocols_reproduction_raw.csv") if (T / "protocols_reproduction_raw.csv").stat().st_size > 5 else pd.DataFrame()
    if len(Y):
        g = Y.groupby(["d", "sc", "method", "arrangement"]).agg(runs=("diff", "size"), identical=("diff", lambda v: int((np.abs(v) < 1e-12).sum())), max_diff=("diff", lambda v: float(100 * np.abs(v).max()))).reset_index()
        g.to_csv(T / "protocols_reproduction.csv", index=False)
        N["repro"] = {"runs": int(len(Y)), "identical": int((Y["diff"].abs() < 1e-12).sum()), "max": float(100 * Y["diff"].abs().max())}
    N["centralized"] = CENTRALIZED
    json.dump(N, open(T / "protocols_numbers.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("done;", len(R), "rows")


if __name__ == "__main__":
    main()
