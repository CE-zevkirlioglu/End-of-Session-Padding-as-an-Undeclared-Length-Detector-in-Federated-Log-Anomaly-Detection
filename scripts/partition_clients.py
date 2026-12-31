"""Non-IID partitioning: session types and the IID, Dirichlet and BGL natural partitions.

Usage : python scripts/partition_clients.py
Input : data/processed/<DATASET>/sessions/
Output: data/processed/<DATASET>/partition/{partition.parquet, types.npz, summary.json}
        outputs/tables/partition_*.csv, outputs/figures/partition_*.png/.pdf
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fllog.config import load_config  # noqa: E402
from fllog.partition import (  # noqa: E402
    assign_types, client_event_counts, client_transition_counts, client_type_matrix, fit_session_types, js_divergence, partition_by_type,
    session_frequencies,
)
from fllog.paths import TABLE_DIR, PROCESSED_DIR, ensure_dirs  # noqa: E402
from fllog.plotting import COLORS, DATASET_COLOR, apply_style, plt, save, fmt_int  # noqa: E402
from fllog.seed import make_rng  # noqa: E402
from fllog.windows import SessionStore  # noqa: E402

T = TABLE_DIR
SCEN_LABEL = {"iid": "IID", "dir0.5": "Dir(α = 0.5)", "dir0.1": "Dir(α = 0.1)", "natural": "BGL-natural"}
SPLIT_CODE = {"train": 0, "validation": 1, "test": 2, "drift": 3}


def pct(x: float, nd: int = 2) -> str:
    return f"{x:.{nd}f}"


def client_stats(st, owner, K, types, C, V, split, label, lengths):
    """Per-client statistics and heterogeneity measures for one partition."""
    tr = (split == 0) & (label == 0)
    te = split == 2
    te_n = te & (label == 0)                                   # local coverage is measured on NORMAL test sessions only
    sess_tr, sess_te = np.flatnonzero(tr), np.flatnonzero(te_n)
    ev_tr = client_event_counts(st, sess_tr, owner[tr], K, V).astype(float)
    ev_te = client_event_counts(st, sess_te, owner[te_n], K, V).astype(float)
    glob = ev_tr.sum(axis=0)
    tc = client_transition_counts(st, sess_tr, owner[tr], K, V).astype(float)
    tc_glob = tc.sum(axis=0)
    tm = client_type_matrix(owner[tr], types[tr], K, C).astype(float)
    rows = []
    for k in range(K):
        m = owner == k
        n_tr = int((m & tr).sum())
        seen = ev_tr[k] > 0
        unseen_share = float(ev_te[k][~seen].sum() / ev_te[k].sum()) if ev_te[k].sum() else 0.0
        n_te, n_te_an = int((m & te).sum()), int((m & te & (label == 1)).sum())
        rows.append({
            "client": k + 1, "train_normal_sessions": n_tr, "train_samples": int(np.maximum(lengths[m & tr] - 1, 0).sum()),
            "validation_sessions": int((m & (split == 1)).sum()), "test_sessions": n_te, "test_anomalous": n_te_an,
            "test_anomalous_share": n_te_an / n_te if n_te else 0.0,
            "type_count": int((tm[k] / max(tm[k].sum(), 1) >= 0.01).sum()), "dominant_type": int(tm[k].argmax()) + 1,
            "dominant_type_share": float(tm[k].max() / max(tm[k].sum(), 1)), "distinct_events": int(seen.sum()),
            "js_event": js_divergence(ev_tr[k], glob) if ev_tr[k].sum() else float("nan"),
            "js_transition": js_divergence(tc[k], tc_glob) if tc[k].sum() else float("nan"),
            "locally_unseen_test_share": unseen_share,
        })
    df = pd.DataFrame(rows)
    sizes = df["train_normal_sessions"].to_numpy(dtype=float)
    summary = {
        "js_event_mean": float(np.nanmean(df["js_event"])), "js_event_max": float(np.nanmax(df["js_event"])),
        "js_transition_mean": float(np.nanmean(df["js_transition"])), "js_transition_max": float(np.nanmax(df["js_transition"])),
        "js_type_mean": float(np.mean([js_divergence(tm[k], tm.sum(axis=0)) for k in range(K) if tm[k].sum() > 0])),
        "size_cv": float(sizes.std() / sizes.mean()), "smallest_train": int(sizes.min()), "largest_train": int(sizes.max()),
        "clients_without_test_anomaly": int((df["test_anomalous"] == 0).sum()),
        "locally_unseen_mean": float(df["locally_unseen_test_share"].mean()), "locally_unseen_max": float(df["locally_unseen_test_share"].max()),
        "dominant_type_share_mean": float(df["dominant_type_share"].mean()), "distinct_events_mean": float(df["distinct_events"].mean()),
    }
    return df, summary, tm


TBIRD_FAMILIES = ["an", "bn", "cn", "dn", "en"]


def nat_names(d: str) -> list[str]:
    """Client names in the natural partition."""
    if d == "BGL":
        return [f"R{k}x row" for k in range(8)] + ["No location"]
    return [f"{f} family" for f in TBIRD_FAMILIES] + ["Management nodes"]


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["HDFS", "BGL"])
    ap.add_argument("--prefix", default="partition_", help="prefix of the table and figure names")
    a = ap.parse_args()
    DATASETS, PFX = tuple(a.datasets), a.prefix
    ensure_dirs()
    apply_style()
    cfg = load_config()
    K, C = cfg["partition"]["num_clients"], cfg["partition"]["num_session_types"]
    seeds = cfg["experiment"]["seeds"]
    alphas = cfg["partition"]["alphas"]
    results = {}
    type_rows, kmeans_rows, client_rows, summary_rows = [], [], [], []

    for d in DATASETS:
        sdir = PROCESSED_DIR / d / "sessions"
        out = PROCESSED_DIR / d / "partition"
        out.mkdir(parents=True, exist_ok=True)
        st = SessionStore.from_parquet(sdir / "sessions.parquet")
        meta = json.load(open(sdir / "summary.json", encoding="utf-8"))
        V = meta["vocab_size"]
        vocab = pd.read_csv(sdir / "vocab.csv", keep_default_na=False).set_index("event_id")["template"]
        cols = ["session_id"] + (["group"] if d != "HDFS" else [])
        tbl = pq.read_table(sdir / "sessions.parquet", columns=cols).to_pandas()
        split = np.array([SPLIT_CODE[s] for s in st.splits], dtype=np.int8)
        label, lengths = st.labels, st.lengths
        tr = (split == 0) & (label == 0)

        # ── session types
        X = session_frequencies(st, np.arange(len(st)), V)
        centers = fit_session_types(X[tr], C, seed=cfg["partition"]["type_seed"])
        types = assign_types(X, centers)
        np.savez_compressed(out / "types.npz", centers=centers)
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score
        sub = make_rng(0, d, "silhouette").choice(int(tr.sum()), size=min(20000, int(tr.sum())), replace=False)
        Xtr = X[tr]
        for c in (4, 5, 6, 8, 10, 12):
            km = KMeans(n_clusters=c, n_init=5, random_state=0).fit(Xtr)
            sz = np.bincount(km.labels_, minlength=c)
            kmeans_rows.append([d, c, pct(float(km.inertia_), 1), pct(float(silhouette_score(Xtr[sub], km.labels_[sub])), 3),
                                pct(100 * sz.min() / len(Xtr)) + "%", pct(100 * sz.max() / len(Xtr), 1) + "%", "SELECTED" if c == C else ""])
        for c in range(C):
            m = types == c
            top = np.argsort(-centers[c])[:3]
            desc = " · ".join(f"E{e} {pct(100 * float(centers[c][e]), 0)}%" for e in top if centers[c][e] >= 0.03)
            tpl = "; ".join(f"E{e}: {vocab.get(int(e), '?')[:70]}" for e in top[:2])
            type_rows.append([d, f"T{c + 1}", fmt_int((m & tr).sum()), pct(100 * (m & tr).sum() / tr.sum(), 1) + "%",
                              fmt_int((m & (label == 1)).sum()), pct(100 * (m & (label == 1)).sum() / max(m.sum(), 1), 1) + "%",
                              pct(float(np.median(lengths[m])), 0), desc, tpl])

        # ── partitions
        strata = (split.astype(np.int64) * 2 + label).astype(np.int64)
        min_train = int(math.ceil(cfg["partition"]["min_client_share"] * tr.sum()))
        owners: dict[str, np.ndarray] = {}
        attempts: dict[str, int] = {}
        for seed in seeds:
            for scen, alpha in [("iid", None)] + [(f"dir{a}", a) for a in alphas]:
                o, _, att = partition_by_type(types, strata, K, alpha, make_rng(seed, d, "partition", scen), train_mask=tr, min_train=min_train)
                owners[f"{scen}_s{seed}"] = o
                attempts[f"{scen}_s{seed}"] = att
        n_clients = {s: K for s in ("iid",) + tuple(f"dir{a}" for a in alphas)}
        if d == "BGL":
            g = tbl["group"].astype(str).to_numpy()
            nat = np.array([int(x[1]) if x.startswith("R") else 8 for x in g], dtype=np.int8)   # rows R0x … R7x, no location = client 9
            owners["natural"] = nat
            n_clients["natural"] = 9
        elif d == "Thunderbird":
            g = tbl["group"].astype(str).to_numpy()
            fam = {f: i for i, f in enumerate(TBIRD_FAMILIES)}
            nat = np.array([fam.get(x.split("-")[0], len(TBIRD_FAMILIES)) for x in g], dtype=np.int8)   # families an…en, management nodes = client 6
            owners["natural"] = nat
            n_clients["natural"] = len(TBIRD_FAMILIES) + 1
        table = {"session_id": pa.array(tbl["session_id"].to_numpy()), "type": pa.array(types)}
        table.update({k: pa.array(v.astype(np.int8)) for k, v in owners.items()})
        pq.write_table(pa.table(table), out / "partition.parquet", compression="zstd")

        # ── statistics
        res = {"type_count": C, "client_count": n_clients, "min_train_sessions": min_train, "attempts": attempts, "scenarios": {}}
        mats = {}
        for scen in n_clients:
            Kc = n_clients[scen]
            keys = [scen] if scen == "natural" else [f"{scen}_s{s}" for s in seeds]
            per_seed = []
            for key in keys:
                df, summ, tm = client_stats(st, owners[key], Kc, types, C, V, split, label, lengths)
                per_seed.append(summ)
                if key in (scen, f"{scen}_s0"):
                    mats[scen] = (tm, df)
                    for r in df.itertuples():
                        name = f"C{r.client}" if scen != "natural" else nat_names(d)[r.client - 1]
                        client_rows.append([d, SCEN_LABEL[scen], name, fmt_int(r.train_normal_sessions), fmt_int(r.train_samples), fmt_int(r.validation_sessions),
                                            fmt_int(r.test_sessions), fmt_int(r.test_anomalous), pct(100 * r.test_anomalous_share, 1) + "%", r.type_count,
                                            f"T{r.dominant_type} ({pct(100 * r.dominant_type_share, 0)}%)", r.distinct_events, pct(r.js_event, 3), pct(r.js_transition, 3),
                                            pct(100 * r.locally_unseen_test_share, 2) + "%"])
            agg = {k: (float(np.mean([p[k] for p in per_seed])), float(np.std([p[k] for p in per_seed]))) for k in per_seed[0]}
            res["scenarios"][scen] = {k: {"mean": v[0], "std": v[1]} for k, v in agg.items()}
            pm = lambda k, nd=3, mult=1.0: pct(mult * agg[k][0], nd) + (" ± " + pct(mult * agg[k][1], nd) if len(per_seed) > 1 else "")
            summary_rows.append([d, SCEN_LABEL[scen], Kc, len(per_seed), pm("js_event_mean"), pm("js_event_max"), pm("js_transition_mean"), pm("js_transition_max"), pm("js_type_mean"), pm("size_cv", 2),
                                 fmt_int(min(p["smallest_train"] for p in per_seed)), fmt_int(max(p["largest_train"] for p in per_seed)),
                                 pm("dominant_type_share_mean", 1, 100.0), pm("distinct_events_mean", 1), pm("locally_unseen_mean", 2, 100.0),
                                 pm("locally_unseen_max", 2, 100.0), pm("clients_without_test_anomaly", 1)])
        results[d] = res
        json.dump(res, open(out / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

        # ── heat maps
        scens = list(n_clients)
        fig, axes = plt.subplots(1, len(scens), figsize=(3.55 * len(scens) + 0.6, 4.2), sharey=False)
        for ax, scen in zip(np.atleast_1d(axes), scens):
            tm, df = mats[scen]
            share = 100 * tm / np.maximum(tm.sum(axis=1, keepdims=True), 1)
            im = ax.imshow(share, cmap="Blues", vmin=0, vmax=100, aspect="auto")
            for i in range(share.shape[0]):
                for j in range(share.shape[1]):
                    if share[i, j] >= 5:
                        ax.text(j, i, pct(share[i, j], 0), ha="center", va="center", fontsize=7, color="white" if share[i, j] > 55 else "#222")
            ax.set_xticks(range(C)); ax.set_xticklabels([f"T{c + 1}" for c in range(C)])
            if scen == "natural":
                names = [n.replace(" row", "").replace(" family", "").replace("Management nodes", "Management") for n in nat_names(d)]
            else:
                names = [f"C{k + 1}" for k in range(share.shape[0])]
            ax.set_yticks(range(share.shape[0]))
            ax.set_yticklabels([f"{n} ({fmt_int(s)})" for n, s in zip(names, df["train_normal_sessions"])], fontsize=8)
            ax.set_title(f"{SCEN_LABEL[scen]} · JS = {pct(results[d]['scenarios'][scen]['js_transition_mean']['mean'], 2)}", fontsize=10)
            ax.set_xlabel("Session type")
            ax.grid(False)
        np.atleast_1d(axes)[0].set_ylabel("Client (number of normal training sessions)")
        fig.suptitle(f"{d}: as α decreases each client is confined to a few session types (cell: share of the type in the client training sessions, %)", fontsize=10.5, y=1.0)
        fig.tight_layout()
        save(fig, f"{PFX}heatmap_{d.lower()}")

    # ── tables
    pd.DataFrame(type_rows, columns=["Dataset", "Type", "Normal training sessions", "Share", "Anomalous sessions of this type (all splits)", "Anomalous share within the type",
                                     "Median length", "Dominant events (share at the centroid)", "Templates"]).to_csv(T / f"{PFX}session_types.csv", index=False)
    pd.DataFrame(kmeans_rows, columns=["Dataset", "Number of types (C)", "Within-cluster sum of squares", "Silhouette", "Smallest type", "Largest type", "Decision"]).to_csv(T / f"{PFX}type_count_selection.csv", index=False)
    pd.DataFrame(client_rows, columns=["Dataset", "Scenario", "Client", "Normal training sessions", "Training samples", "Validation sessions", "Test sessions", "Test anomalous",
                                       "Test anomalous share", "Number of types (≥ 1%)", "Dominant type", "Distinct events", "JS (event distribution)", "JS (transition distribution)", "Share of locally unseen events in normal test sessions"]
                 ).to_csv(T / f"{PFX}client_statistics.csv", index=False)
    pd.DataFrame(summary_rows, columns=["Dataset", "Scenario", "Clients (K)", "Seeds", "Mean JS (event)", "Max JS (event)", "Mean JS (transition)", "Max JS (transition)", "Mean JS (type)", "Coefficient of variation of size",
                                        "Smallest client (sessions)", "Largest client (sessions)", "Mean share of the dominant type (%)", "Distinct events per client",
                                        "Locally unseen events in normal test (%), mean", "Locally unseen events in normal test (%), worst client", "Clients without test anomalies"]
                 ).to_csv(T / f"{PFX}heterogeneity_summary.csv", index=False)

    # ── heterogeneity summary figure
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    order = ["iid", "dir0.5", "dir0.1", "natural"]
    width = 0.36
    for i, d in enumerate(DATASETS):
        xs, ys, es = [], [], []
        for j, scen in enumerate(order):
            if scen in results[d]["scenarios"]:
                xs.append(j + (i - 0.5) * width); ys.append(results[d]["scenarios"][scen]["js_transition_mean"]["mean"]); es.append(results[d]["scenarios"][scen]["js_transition_mean"]["std"])
        ax.bar(xs, ys, width, yerr=es, color=DATASET_COLOR.get(d, COLORS["green"]), label=d, capsize=3, error_kw={"lw": 1})
        for x, y, e in zip(xs, ys, es):
            ax.text(x, y + e + 0.012, pct(y, 2), ha="center", fontsize=8.5)
    ax.set_xticks(range(len(order))); ax.set_xticklabels([SCEN_LABEL[s] for s in order])
    ax.set_ylabel("JS divergence of the client transition\ndistribution from the global one (mean, bits)")
    ax.legend(loc="upper left")
    ax.set_title("Heterogeneity grows as α decreases. It is strong on BGL and limited on HDFS")
    save(fig, f"{PFX}heterogeneity_summary")

    for name in (f"{PFX}session_types", f"{PFX}type_count_selection", f"{PFX}heterogeneity_summary"):
        print("==", name); print(open(T / f"{name}.csv", encoding="utf-8").read())
    print(json.dumps({d: {"max_attempts": max(results[d]["attempts"].values()), "min": results[d]["min_train_sessions"]} for d in results}))


if __name__ == "__main__":
    main()
