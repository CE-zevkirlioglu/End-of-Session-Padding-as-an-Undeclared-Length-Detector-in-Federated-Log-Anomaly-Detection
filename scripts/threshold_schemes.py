"""Decision layer analysis: hybrid and federated threshold schemes, and a breakdown of false alarms.

No training is done. The decision rule is recomputed from the stored session scores (.npz) of
federated runs and the effect of where the threshold is selected is measured.

Usage : python scripts/threshold_schemes.py [--datasets BGL HDFS Thunderbird] [--out DIR]
Input : results/federated_base/<DATASET>/<scenario>_<method>_s<seed>.{json,npz}, data/processed/<DATASET>/{federated,sessions}
Output: <out>/threshold_schemes.csv, threshold_schemes_per_run.csv, false_alarm_breakdown.csv,
        hybrid_m_sensitivity.csv, threshold_recomputation_check.csv

Threshold schemes (all use validation data only; raw scores are not shared, clients send the server
only confusion counts for candidate thresholds):
  client        every client selects its rule and threshold on its own validation data (the primary scheme)
  shared        one rule and threshold over the validation sessions of all clients
  hybrid-m      a client with at least m anomalous validation sessions uses its own threshold, the others use the shared one
  cv-federated  the federation selects one of the two schemes by cross-validation (everyone uses the same scheme)
  cv-client     every client selects the scheme that does better on its own held-out validation folds

In every scheme the model is taken from the round with the highest validation F1.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

CODES = Path(__file__).resolve().parents[1]
UNK_ID, MIN_ANOM = 1, 10
M_LIST = (5, 10, 20, 30, 50)
M_DEFAULT = 10
CV_REPEATS, CV_SEED = 5, 0
METHODS = {"head_sharing": "Head sharing (6 rounds)", "fedavg": "FedAvg, 6 rounds"}
SC_LABEL = {"iid": "IID", "dir0.5": "Dirichlet α=0.5", "dir0.1": "Dirichlet α=0.1", "natural": "Natural"}
REG_LABEL = {"client": "Client threshold (primary scheme)", "shared": "Shared threshold", "hybrid": f"Hybrid (m = {M_DEFAULT})",
          "cv-federated": "Federated scheme selection (cross-validation)", "cv-client": "Per-client scheme selection (cross-validation)"}


# ---------------------------------------------------------------- decision rule (same as fllog.fleval / fllog.train)
def conf(pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.array([(pred & y).sum(), (pred & ~y).sum(), (~pred & y).sum(), (~pred & ~y).sum()], dtype=np.int64)


def f1_of(c: np.ndarray) -> float:
    tp, fp, fn = int(c[0]), int(c[1]), int(c[2])
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def metrics(c: np.ndarray) -> dict:
    tp, fp, fn, tn = (int(v) for v in c)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "fpr": fp / (fp + tn) if fp + tn else 0.0}


def best_g(maxrank: np.ndarray, y: np.ndarray, g_max: int) -> tuple[int, float]:
    """The g that maximises F1 (smaller g on ties); g = 1 … g_max. Decision: maxrank ≥ g."""
    mr = np.clip(maxrank, 0, g_max + 1)
    pos = np.bincount(mr[y], minlength=g_max + 2)[::-1].cumsum()[::-1]       # pos[g] = anomalous sessions with maxrank ≥ g
    neg = np.bincount(mr[~y], minlength=g_max + 2)[::-1].cumsum()[::-1]
    g = np.arange(1, g_max + 1)
    tp, fp = pos[g], neg[g]
    f1 = np.where(tp > 0, 2 * tp / np.maximum(tp + fp + int(y.sum()), 1), 0.0)
    best, bi = f1[0], 0
    for i in range(1, len(g)):                                               # rule of the original code: switch only if clearly larger
        if f1[i] > best + 1e-12:
            best, bi = f1[i], i
    return int(g[bi]), float(best)


def best_tau(score: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """The probability threshold τ that maximises F1 (decision: score ≥ τ). A session with score −inf is not anomalous at any threshold."""
    order = np.argsort(-score, kind="stable")
    s, ys = score[order], y[order]
    tp, fp = np.cumsum(ys), np.cumsum(~ys)
    f1 = 2 * tp / (tp + fp + int(y.sum()))
    last = np.r_[s[1:] != s[:-1], True] & np.isfinite(s)
    if not last.any():
        return float("inf"), 0.0
    i = int(np.flatnonzero(last)[np.argmax(f1[last])])
    return float(s[i]), float(f1[i])


def fit_rule(maxrank, score, y, g_max) -> tuple[str, float]:
    if not y.any():
        fin = score[np.isfinite(score)]
        return ("tau", float(np.nextafter(fin.max(), np.inf)) if len(fin) else float("inf"))
    g, fg = best_g(maxrank, y, g_max)
    tau, ft = best_tau(score, y)
    return ("tau", tau) if ft >= fg else ("topg", float(g))


def apply_rule(rule, maxrank, score) -> np.ndarray:
    return score >= rule[1] if rule[0] == "tau" else maxrank >= rule[1]


# ---------------------------------------------------------------- data
def load_scenario(d: str, sc: str, seed: int) -> dict:
    base = CODES / "data" / "processed" / d
    name = "natural" if sc == "natural" else f"{sc}_s{seed}"
    fed = pq.read_table(base / "federated" / f"{name}.parquet", columns=["session_id", "client", "events"])
    ref = pq.read_table(base / "sessions" / "sessions.parquet", columns=["session_id", "label", "split"])
    assert fed["session_id"].equals(ref["session_id"])
    ev = fed["events"].combine_chunks()
    return {"events": ev.values.to_numpy().astype(np.int32), "offsets": ev.offsets.to_numpy().astype(np.int64),
            "labels": ref["label"].to_numpy().astype(np.int8), "splits": np.asarray(ref["split"].to_pylist(), dtype=object),
            "client": fed["client"].to_numpy().astype(np.int64)}


def load_scores(npz, t: int, split: str) -> tuple[np.ndarray, np.ndarray]:
    mr = npz[f"r{t}__{split}__maxrank_alarm"].astype(np.int64)
    sc = npz[f"r{t}__{split}__score_alarm"].astype(np.float64)
    sc[(sc == -1.0) & (mr == -1)] = -np.inf                                   # unscored session (stored as −1)
    return mr, sc


# ---------------------------------------------------------------- threshold schemes
def folds(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Two folds stratified by label (0/1)."""
    f = np.zeros(len(y), dtype=np.int8)
    for cls in (True, False):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        f[idx[len(idx) // 2:]] = 1
    return f


def regimes_for_round(mr_v, sc_v, y_v, own_v, K, g_max, cv_folds) -> dict:
    """Per-client rule list for every scheme from the validation data of one round."""
    shared = fit_rule(mr_v, sc_v, y_v, g_max)
    masks = [own_v == k for k in range(K)]
    own = [fit_rule(mr_v[m], sc_v[m], y_v[m], g_max) if m.any() else shared for m in masks]
    n_anom = np.array([int(y_v[m].sum()) for m in masks])
    out = {"shared": [shared] * K, "client": own}
    for m_thr in M_LIST:
        out[f"hybrid-{m_thr}"] = [own[k] if n_anom[k] >= m_thr else shared for k in range(K)]
    # cross-validation: fit on fold A, measure on fold B (both directions, CV_REPEATS repeats)
    c_own, c_sh = np.zeros((K, 4), np.int64), np.zeros((K, 4), np.int64)
    for f in cv_folds:
        for a in (0, 1):
            fit, hold = f == a, f != a
            sh = fit_rule(mr_v[fit], sc_v[fit], y_v[fit], g_max)
            for k in range(K):
                mf, mh = masks[k] & fit, masks[k] & hold
                if not mh.any():
                    continue
                ow = fit_rule(mr_v[mf], sc_v[mf], y_v[mf], g_max) if mf.any() else sh
                c_own[k] += conf(apply_rule(ow, mr_v[mh], sc_v[mh]), y_v[mh])
                c_sh[k] += conf(apply_rule(sh, mr_v[mh], sc_v[mh]), y_v[mh])
    out["_cv"] = {"client": f1_of(c_own.sum(0)), "shared": f1_of(c_sh.sum(0))}      # F1 measured on the held-out folds (for scheme selection)
    out["cv-client"] = [own[k] if (n_anom[k] >= 2 and f1_of(c_own[k]) > f1_of(c_sh[k])) else shared for k in range(K)]
    out["_n_anom"] = n_anom
    out["_shared"] = shared
    return out


def evaluate(rules, mr, sc, y, own, K) -> tuple[np.ndarray, list[np.ndarray]]:
    per = [conf(apply_rule(rules[k], mr[own == k], sc[own == k]), y[own == k]) for k in range(K)]
    return np.sum(per, axis=0), per


def worst_client(per: list[np.ndarray]) -> float:
    f = [f1_of(c) for c in per if c[0] + c[2] >= MIN_ANOM]
    return float(min(f)) if f else float("nan")


# ---------------------------------------------------------------- false alarm breakdown
def session_categories(S: dict, sess: np.ndarray) -> np.ndarray:
    """Event knowledge class of every session: 0 contains an out-of-vocabulary template · 1 contains an event that never
    occurs in the normal training data of the federation · 2 contains an event absent only from the local normal training data of its owner · 3 all events seen locally."""
    ev, off, cl = S["events"], S["offsets"], S["client"]
    V = int(ev.max()) + 1
    K = int(cl.max()) + 1
    train = np.flatnonzero((S["splits"] == "train") & (S["labels"] == 0))
    local = np.zeros((K, V), dtype=bool)
    for s in train:
        local[cl[s], ev[off[s]:off[s + 1]]] = True
    fedset = local.any(0)
    cat = np.empty(len(sess), dtype=np.int8)
    for i, s in enumerate(sess):
        e = np.unique(ev[off[s]:off[s + 1]])
        if (e == UNK_ID).any():
            cat[i] = 0
        elif not fedset[e].all():
            cat[i] = 1
        elif not local[cl[s], e].all():
            cat[i] = 2
        else:
            cat[i] = 3
    return cat


CAT_LABEL = ["Contains an out-of-vocabulary (unseen) template", "Contains an event that never occurs in the normal training data of the federation",
          "Contains an event absent only from the training data of its own client (normal at another client)", "All events seen at its own client"]


# ---------------------------------------------------------------- main flow
def ms(v, nd=2, mult=100.0) -> str:
    v = np.asarray(v, dtype=float) * mult
    v = v[np.isfinite(v)]
    if not len(v):
        return "none"
    s = f"{v.mean():.{nd}f}"
    return s + (" ± " + f"{v.std():.{nd}f}" if len(v) > 1 else "")


def num(x: float, nd=2) -> str:
    return "none" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["HDFS", "BGL", "Thunderbird"])
    ap.add_argument("--out", default=str(CODES / "outputs" / "tables"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pat = re.compile(r"^(iid|dir0\.5|dir0\.1|natural)_(head_sharing|fedavg)-ls\d+r6_s(\d+)\.json$")
    rows, check, fa_rows = [], [], []
    for d in a.datasets:
        rdir = CODES / "results" / "federated_base" / d
        files = sorted(f for f in rdir.glob("*.json") if pat.match(f.name))
        cache: dict = {}
        for f in files:
            sc, method, seed = pat.match(f.name).groups(); seed = int(seed)
            run = json.load(open(f, encoding="utf-8"))
            npz = np.load(f.with_suffix(".npz"))
            key = (sc, 0 if sc == "natural" else seed)
            if key not in cache:
                cache = {key: load_scenario(d, sc, seed)}                    # keep one scenario in memory
                cache[key]["cat_test"] = None
            S = cache[key]
            K, g_max = int(run["K"]), int(run["vocab"]) - 2
            sess = {s: np.flatnonzero(S["splits"] == s) for s in ("validation", "test")}
            y = {s: S["labels"][sess[s]] == 1 for s in sess}
            own = {s: S["client"][sess[s]] for s in sess}
            rng = np.random.default_rng(CV_SEED + 1000 * seed)
            cvf = []
            for _ in range(CV_REPEATS):
                f2 = np.zeros(len(y["validation"]), dtype=np.int8)
                for k in range(K):
                    m = own["validation"] == k
                    f2[m] = folds(y["validation"][m], rng)
                cvf.append(f2)
            per_round, cvf1, picked = {}, {}, {}
            for t in run["eval_rounds"]:
                mv, sv = load_scores(npz, t, "validation")
                mt, st = load_scores(npz, t, "test")
                R = regimes_for_round(mv, sv, y["validation"], own["validation"], K, g_max, cvf)
                per_round[t] = {}
                cvf1[t] = R["_cv"]
                for name, rules in R.items():
                    if name.startswith("_"):
                        continue
                    cv_, _ = evaluate(rules, mv, sv, y["validation"], own["validation"], K)
                    ct_, per_t = evaluate(rules, mt, st, y["test"], own["test"], K)
                    n_own = sum(1 for k in range(K) if rules[k] is not R["_shared"] and rules[k] != R["_shared"])
                    per_round[t][name] = {"val_f1": f1_of(cv_), "test": ct_, "per": per_t, "rules": rules, "n_own": n_own}
            for name in next(iter(per_round.values())):
                t_best = max(per_round, key=lambda t: (per_round[t][name]["val_f1"], -t))    # earlier round on ties (same as np.argmax)
                b = per_round[t_best][name]
                m = metrics(b["test"])
                rows.append({"d": d, "sc": sc, "method": method, "seed": seed, "regime": name, "round": t_best, **m,
                             "worst": worst_client(b["per"]), "n_own": b["n_own"], "K": K})
                if name in ("client", "shared"):
                    picked[name] = (cvf1[t_best][name], dict(rows[-1]))
                if name in ("client", "shared"):                              # compare with the stored result (recomputation check)
                    ev = run["evals"]
                    val = [e["result"]["alarm"][name]["split"]["validation"]["pooled"]["f1"] for e in ev]
                    ref = ev[int(np.argmax(val))]["result"]["alarm"][name]["split"]["test"]["pooled"]["f1"]
                    check.append({"d": d, "sc": sc, "method": method, "seed": seed, "regime": name, "stored": ref, "recomputed": m["f1"]})
                if name == "client":                                         # false alarm breakdown (primary scheme, selected round)
                    if S["cat_test"] is None:
                        S["cat_test"] = session_categories(S, sess["test"])
                    cat = S["cat_test"]
                    mt, st = load_scores(npz, t_best, "test")
                    pred = np.zeros(len(mt), dtype=bool)
                    for k in range(K):
                        mk = own["test"] == k
                        pred[mk] = apply_rule(b["rules"][k], mt[mk], st[mk])
                    for c in range(4):
                        mc = cat == c
                        fa_rows.append({"d": d, "sc": sc, "method": method, "seed": seed, "cat": c,
                                        "n_normal": int((mc & ~y["test"]).sum()), "fp": int((mc & ~y["test"] & pred).sum()),
                                        "n_anom": int((mc & y["test"]).sum()), "tp": int((mc & y["test"] & pred).sum())})
            # federated scheme selection: the held-out fold F1 of the two schemes (each at its own selected round) is compared; clients share only confusion counts
            win = "client" if picked["client"][0] > picked["shared"][0] else "shared"
            rows.append({**picked[win][1], "regime": "cv-federated", "selected": win, "cv_client": picked["client"][0], "cv_shared": picked["shared"][0]})
            last = {r["regime"]: r["f1"] for r in rows[-(len(per_round[t_best]) + 1):]}
            print(f"[{d}] {f.stem}: " + " · ".join(f"{n} {last[n] * 100:.2f}" for n in ('client', 'shared', f'hybrid-{M_DEFAULT}', 'cv-federated', 'cv-client')) + f" · federated selection: {win}", flush=True)

    df = pd.DataFrame(rows)
    ck = pd.DataFrame(check)
    ck["diff"] = (ck["recomputed"] - ck["stored"]) * 100
    ck.to_csv(out / "threshold_recomputation_check.csv", index=False)
    print(f"Recomputation check: {len(ck)} comparisons, largest absolute difference {ck['diff'].abs().max():.4f} points, mean {ck['diff'].abs().mean():.4f}")

    # per run
    kb = df.copy()
    kb.to_csv(out / "threshold_schemes_per_run.csv", index=False)

    # summary table
    main_regs = ["client", "shared", f"hybrid-{M_DEFAULT}", "cv-federated", "cv-client"]
    T = []
    order_d = [x for x in ("HDFS", "BGL", "Thunderbird") if x in set(df.d)]
    for d in order_d:
        for sc in [s for s in ("iid", "dir0.5", "dir0.1", "natural") if s in set(df[df.d == d].sc)]:
            for method in ("head_sharing", "fedavg"):
                g = df[(df.d == d) & (df.sc == sc) & (df.method == method)]
                if g.empty:
                    continue
                base = g[g.regime == "client"].set_index("seed")
                for reg in main_regs:
                    r = g[g.regime == reg].set_index("seed").loc[base.index]
                    diff = (r.f1 - base.f1) * 100
                    p = stats.ttest_rel(r.f1, base.f1).pvalue if reg != "client" and len(r) > 1 and diff.std() > 0 else float("nan")
                    T.append([d, SC_LABEL[sc], METHODS[method], REG_LABEL["hybrid"] if reg.startswith("hybrid") else REG_LABEL[reg],
                              ms(r.f1), ms(r.precision), ms(r.recall), ms(r.fpr), ms(r.worst),
                              "base" if reg == "client" else (("+" if diff.mean() >= 0 else "−") + num(abs(diff.mean())) + " ± " + num(diff.std())),
                              "none" if not np.isfinite(p) else num(p, 3),
                              "none" if reg == "client" else f"{int((diff > 0).sum())}/{len(diff)}",
                              num(r.n_own.mean(), 1) + " / " + str(int(r.K.iloc[0])), len(r)])
    cols = ["Dataset", "Scenario", "Method", "Threshold scheme", "Test F1 (%)", "Precision (%)", "Recall (%)", "FPR (%)", "Worst-client F1 (%)",
            "Difference from client threshold (points)", "p", "Seeds in which it is better", "Clients using their own threshold (mean)", "Seeds"]
    pd.DataFrame(T, columns=cols).to_csv(out / "threshold_schemes.csv", index=False)

    # sensitivity to m (head sharing only)
    Mrows = []
    for d in order_d:
        for sc in [s for s in ("iid", "dir0.5", "dir0.1", "natural") if s in set(df[df.d == d].sc)]:
            g = df[(df.d == d) & (df.sc == sc) & (df.method == "head_sharing")]
            if g.empty:
                continue
            base = g[g.regime == "client"].set_index("seed")
            row = [d, SC_LABEL[sc], ms(base.f1)]
            for m_thr in M_LIST:
                r = g[g.regime == f"hybrid-{m_thr}"].set_index("seed").loc[base.index]
                diff = (r.f1 - base.f1) * 100
                row.append(ms(r.f1) + " (" + ("+" if diff.mean() >= 0 else "−") + num(abs(diff.mean())) + ")")
            row.append(ms(g[g.regime == "shared"].set_index("seed").loc[base.index].f1))
            Mrows.append(row)
    pd.DataFrame(Mrows, columns=["Dataset", "Scenario", "Client threshold"] + [f"Hybrid, m = {m}" for m in M_LIST] + ["Shared threshold"]).to_csv(
        out / "hybrid_m_sensitivity.csv", index=False)

    # false alarm breakdown
    fa = pd.DataFrame(fa_rows)
    F = []
    for d in order_d:
        for sc in [s for s in ("iid", "dir0.5", "dir0.1", "natural") if s in set(fa[fa.d == d].sc)]:
            for method in ("head_sharing", "fedavg"):
                g = fa[(fa.d == d) & (fa.sc == sc) & (fa.method == method)]
                if g.empty:
                    continue
                tot_fp = g.groupby("seed").fp.sum()
                for c in range(4):
                    h = g[g.cat == c].set_index("seed")
                    share_n = h.n_normal / g.groupby("seed").n_normal.sum()
                    share_fp = h.fp / tot_fp.replace(0, np.nan)
                    rate = h.fp / h.n_normal.replace(0, np.nan)
                    rec = h.tp / h.n_anom.replace(0, np.nan)
                    F.append([d, SC_LABEL[sc], METHODS[method], CAT_LABEL[c], ms(share_n, 1), num(h.fp.mean(), 1), ms(share_fp, 1), ms(rate, 1),
                              num(h.n_anom.mean(), 1), ms(rec, 1), len(h)])
    pd.DataFrame(F, columns=["Dataset", "Scenario", "Method", "Event knowledge class of the session", "Share of normal test sessions (%)",
                             "False alarms (mean)", "Share of false alarms (%)", "False alarm rate within the class (%)",
                             "Anomalous sessions (mean)", "Recall within the class (%)", "Seeds"]).to_csv(out / "false_alarm_breakdown.csv", index=False)
    print("Tables written:", out)


if __name__ == "__main__":
    main()
