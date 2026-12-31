"""Federated Drain: local parsing, HMAC vocabulary, reconciliation, and comparison with centralized parsing.

Usage : python scripts/federated_drain.py
Input : data/processed/<DATASET>/{reference,sessions,partition}/
Output: data/processed/<DATASET>/federated/<scenario>.parquet (event sequence per session with global vocabulary ids),
        data/processed/<DATASET>/federated/summary.json, outputs/tables/fed_drain_*.csv
"""

from __future__ import annotations

import calendar
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fllog.config import load_config  # noqa: E402
from fllog.fed_drain import ClientParser, build_dictionary, canonicalize, digest, message_level_map, protocol_bytes  # noqa: E402
from fllog.parsing import UNK_ID  # noqa: E402
from fllog.paths import TABLE_DIR, PROCESSED_DIR, ensure_dirs  # noqa: E402
from fllog.plotting import fmt_int  # noqa: E402
from fllog.windows import SessionStore  # noqa: E402

T = TABLE_DIR
SPLIT_CODE = {"train": 0, "validation": 1, "test": 2, "drift": 3}
SCEN_LABEL = {"iid": "IID", "dir0.5": "Dir(α = 0.5)", "dir0.1": "Dir(α = 0.1)", "natural": "BGL-natural"}
VARIANTS = [("V0", "Raw template digest"), ("V1", "Canonical digest"), ("V2", "Canonical digest + reconciliation"),
            ("V3", "V2 + message-level reconciliation (local messages)"), ("V4", "V3 + the full message digest dictionary")]   # V3/V4: message-level variants


def pct(x: float, nd: int = 2) -> str:
    return f"{x:.{nd}f}"


def line_sessions(dataset: str, cfg, session_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For every log line, the index of its session (in sessions.parquet order) and its unique message number."""
    ref = PROCESSED_DIR / dataset / "reference" / "lines.parquet"
    if dataset == "HDFS":
        tbl = pq.read_table(ref, columns=["blk", "msg_uid"])
        blk = tbl["blk"].combine_chunks().flatten().to_numpy()
        order = np.argsort(session_ids, kind="stable")
        pos = np.searchsorted(session_ids[order], blk)
        return order[pos].astype(np.int32), tbl["msg_uid"].to_numpy()
    saved = PROCESSED_DIR / dataset / "sessions" / "line_session.npy"
    if saved.exists():                                           # use the line → session mapping if build_sessions.py stored it
        return np.load(saved), pq.read_table(ref, columns=["msg_uid"])["msg_uid"].to_numpy()
    tbl = pq.read_table(ref, columns=["epoch", "node", "msg_uid"])
    epoch = tbl["epoch"].to_numpy()
    node = tbl["node"].combine_chunks()
    names, codes = node.dictionary.to_pylist(), node.indices.to_numpy()
    grp = [(re.match(r"^(R\d\d)", n).group(1) if re.match(r"^(R\d\d)", n) else "OTHER") for n in names]
    groups = sorted(set(grp) - {"OTHER"}) + (["OTHER"] if "OTHER" in grp else [])
    line_group = np.array([groups.index(g) for g in grp], dtype=np.int64)[codes]
    key = (epoch - int(epoch[0])) // (cfg["data"]["bgl_window_hours"] * 3600) * 1000 + line_group
    ukey = np.unique(key)
    assert len(ukey) == len(session_ids)
    return np.searchsorted(ukey, key).astype(np.int32), tbl["msg_uid"].to_numpy()


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["HDFS", "BGL"])
    ap.add_argument("--scenarios", nargs="+", default=["iid", "dir0.5", "dir0.1"])
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--prefix", default="fed_drain_", help="prefix of the table names")
    ap.add_argument("--final", default="V2", choices=["V2", "V3", "V4"], help="final protocol used for the session sequences (V4 for Thunderbird)")
    a = ap.parse_args()
    DATASETS, PFX = tuple(a.datasets), a.prefix
    ensure_dirs()
    cfg = load_config()
    seeds = a.seeds if a.seeds is not None else cfg["experiment"]["seeds"]
    rows_var, rows_sum, rows_client, results = [], [], [], {}

    for d in DATASETS:
        t0 = time.time()
        sdir = PROCESSED_DIR / d / "sessions"
        out = PROCESSED_DIR / d / "federated"
        out.mkdir(parents=True, exist_ok=True)
        st = SessionStore.from_parquet(sdir / "sessions.parquet")
        meta = json.load(open(sdir / "summary.json", encoding="utf-8"))
        part = pq.read_table(PROCESSED_DIR / d / "partition" / "partition.parquet").to_pandas()
        session_ids = part["session_id"].to_numpy()
        uniq = pd.read_csv(PROCESSED_DIR / d / "reference" / "unique_messages.csv", keep_default_na=False)
        msgs = list(uniq["masked_message"])
        U = len(msgs)
        lsess, uid = line_sessions(d, cfg, session_ids)
        assert (np.bincount(lsess, minlength=len(st)) == st.lengths).all(), "line → session mapping is inconsistent"
        order = np.argsort(lsess, kind="stable")                    # line order sorted by session (same as sessions.parquet)
        central_of_uid = np.zeros(U, dtype=np.int32)
        central_of_uid[uid[order]] = st.events
        split_s = np.array([SPLIT_CODE[s] for s in st.splits], dtype=np.int64)
        lsplit = split_s[lsess]
        n_lines = len(uid)
        line_no = np.arange(n_lines, dtype=np.int64)
        central_unk = {s: float((central_of_uid[uid[lsplit == c]] == UNK_ID).mean()) for s, c in SPLIT_CODE.items() if (lsplit == c).any()}
        central_vocab = meta["vocab_size"]
        print(f"[{d}] preparation {time.time() - t0:.0f} s · unique messages {U:,} · centralized vocabulary {central_vocab}", flush=True)

        scen_keys = [(s, f"{s}_s{seed}", seed) for s in a.scenarios for seed in seeds] + ([("natural", "natural", 0)] if d != "HDFS" else [])
        per_scen: dict[str, list] = {}
        results[d] = {"central_vocab": central_vocab, "central_unk": central_unk, "scenarios": {}}
        for scen, key_name, seed in scen_keys:
            owner_s = part[key_name].to_numpy().astype(np.int64)
            K = int(owner_s.max()) + 1
            lown = owner_s[lsess]
            hkey = hashlib.sha256(f"fllog-hmac|{d}|{seed}".encode()).digest()   # secret key shared by the clients (unknown to the server)
            # client × unique message: line count per split and first appearance in training
            cnt = np.zeros((4, K, U), dtype=np.int64)
            np.add.at(cnt, (lsplit, lown, uid), 1)
            first = np.full(K * U, np.iinfo(np.int64).max, dtype=np.int64)
            tr = lsplit == 0
            np.minimum.at(first, lown[tr] * U + uid[tr], line_no[tr])
            first = first.reshape(K, U)

            parsers, raw_digest, local_of, msg_digest_c, msg_digest_r, seen_any = [], [], [], [], [], []
            for k in range(K):
                tr_u = np.flatnonzero(cnt[0, k] > 0)
                tr_u = tr_u[np.argsort(first[k, tr_u], kind="stable")]
                c = ClientParser(hkey, cfg["parsing"]["depth"], cfg["parsing"]["sim_th"]).fit(msgs[u] for u in tr_u)
                parsers.append(c)
                raw_digest.append({lid: digest(hkey, tpl) for lid, tpl in c.drain.templates().items()})
                need = np.flatnonzero(cnt[:, k].sum(axis=0) > 0)
                seen_any.append(need)
                loc = {}
                for u in need:
                    cl = c.drain._drain.match(msgs[u])
                    loc[int(u)] = None if cl is None else cl.cluster_id - 1 + 2
                local_of.append(loc)
            uploads_c = [c.upload(with_neighbors=True) for c in parsers]
            uploads_r = [{"digests": sorted(set(rd.values())), "neighbors": {}} for rd in raw_digest]

            msg_dg = {}                                                  # message → canonical message digest (V3/V4)
            def msg_digest(u: int) -> str:
                if u not in msg_dg:
                    msg_dg[u] = digest(hkey, canonicalize(msgs[u]))
                return msg_dg[u]

            def ids_for(variant: str, fallback: bool) -> tuple[np.ndarray, dict, dict]:
                if variant in ("V3", "V4"):
                    tab, G, stats = ids_for("V2", fallback)
                    claims = {}
                    for k in range(K):
                        for u in np.flatnonzero(cnt[0, k] > 0):
                            lid = local_of[k][int(u)]
                            if lid is not None:
                                claims.setdefault(msg_digest(int(u)), []).append(G[parsers[k].template_digest[lid]])
                    M = message_level_map(claims)
                    for k in range(K):
                        own = cnt[0, k] > 0
                        for u in local_of[k]:
                            if variant == "V4" or own[u]:
                                v = M.get(msg_digest(u))
                                if v is not None:
                                    tab[k, u] = v
                    stats = dict(stats, message_digests=len(M), message_upload=int(sum((cnt[0, k] > 0).sum() for k in range(K))), message_id=M)
                    return tab, G, stats
                if variant == "V0":
                    G, stats = build_dictionary(uploads_r, reconcile=False)
                else:
                    G, stats = build_dictionary(uploads_c, reconcile=(variant == "V2"))
                tab = np.full((K, U), -1, dtype=np.int32)
                for k in range(K):
                    c = parsers[k]
                    for u, lid in local_of[k].items():
                        if lid is not None:
                            dg = raw_digest[k][lid] if variant == "V0" else c.template_digest[lid]
                            tab[k, u] = G.get(dg, UNK_ID)
                        elif fallback:
                            form = msgs[u] if variant == "V0" else canonicalize(msgs[u])
                            tab[k, u] = G.get(digest(hkey, form), UNK_ID)
                        else:
                            tab[k, u] = UNK_ID
                return tab, G, stats

            def metrics(tab: np.ndarray) -> dict:
                trc = cnt[0]                                              # K × U training line counts
                tot = trc.sum()
                # consistency across clients: does the same message get the same id at the clients that saw it in training?
                seen = trc > 0
                ids = np.where(seen, tab, -1)
                mx = ids.max(axis=0)
                mn = np.where(seen, tab, np.iinfo(np.int32).max).min(axis=0)
                inconsistent = (seen.sum(axis=0) > 0) & (mx != mn)
                incons_share = float(trc[:, inconsistent].sum() / tot)
                # a centralized event split over federated ids / a federated id merging several centralized events
                pairs = {}
                for k in range(K):
                    us = np.flatnonzero(seen[k])
                    for u in us:
                        key = (int(central_of_uid[u]), int(tab[k, u]))
                        pairs[key] = pairs.get(key, 0) + int(trc[k, u])
                fed_per_central, central_per_fed = {}, {}
                for (ce, fe), n in pairs.items():
                    fed_per_central.setdefault(ce, {})[fe] = n
                    central_per_fed.setdefault(fe, {})[ce] = n
                split_lines = sum(sum(v.values()) - max(v.values()) for v in fed_per_central.values())
                merged_lines = sum(sum(v.values()) - max(v.values()) for v in central_per_fed.values())
                unk = {}
                for s, cidx in SPLIT_CODE.items():
                    n = cnt[cidx].sum()
                    if n:
                        unk[s] = float(cnt[cidx][tab == UNK_ID].sum() / n)
                return {"inconsistent_lines": incons_share, "split_lines": float(split_lines / tot), "merged_lines": float(merged_lines / tot), "unk": unk}

            rec = {"K": K, "local_templates": [c.drain.num_templates for c in parsers], "variant": {}}
            for v, _ in VARIANTS:
                tab_nf, G, stats = ids_for(v, fallback=False)
                tab_f, _, _ = ids_for(v, fallback=True)
                m_nf, m_f = metrics(tab_nf), metrics(tab_f)
                rec["variant"][v] = {"vocab": stats["vocab_size"], "digest_count": stats["digest_count"], "reconciled": stats["reconciled_digests"],
                                     "inconsistent_lines": m_f["inconsistent_lines"], "split_lines": m_f["split_lines"], "merged_lines": m_f["merged_lines"],
                                     "unk_no_fallback": m_nf["unk"], "unk_with_fallback": m_f["unk"]}
                if v in ("V3", "V4"):
                    rec["variant"][v]["vocab"] = int(len(np.unique(tab_f[tab_f > UNK_ID]))) + 2   # number of ids in use
                    rec["variant"][v]["message_digests"] = stats["message_digests"]
                    rec["variant"][v]["message_upload"] = stats["message_upload"]
                if v == a.final:
                    final_tab, final_G, final_stats = tab_f, G, stats
            # sharing statistics (canonical digests)
            dsets = [set(u["digests"]) for u in uploads_c]
            union = set().union(*dsets)
            n_holders = {dg: sum(dg in s for s in dsets) for dg in union}
            rec["shared_fraction"] = float(np.mean([n >= 2 for n in n_holders.values()]))
            rec["all_clients_fraction"] = float(np.mean([n == K for n in n_holders.values()]))
            jac = [len(dsets[i] & dsets[j]) / len(dsets[i] | dsets[j]) for i in range(K) for j in range(i + 1, K)]
            rec["jaccard_mean"] = float(np.mean(jac))
            rec["bytes"] = protocol_bytes(uploads_c, final_G)
            if a.final in ("V3", "V4"):                                  # message pairs (digest + proposed id) up; ids down
                up_m = final_stats["message_upload"] * (32 + 2)
                down_m = final_stats["message_upload"] * 2 if a.final == "V3" else K * final_stats["message_digests"] * (32 + 2)
                rec["bytes"] = {**rec["bytes"], "message_upload": up_m, "message_download": down_m, "total": rec["bytes"]["total"] + up_m + down_m}
            per_scen.setdefault(scen, []).append(rec)

            # ── final protocol (--final; default V2 + fallback matching): event sequences per session
            ev_line = final_tab[lown, uid]
            assert (ev_line >= UNK_ID).all()
            ev_sorted = ev_line[order].astype(np.int32)
            n_unk = np.add.reduceat((ev_sorted == UNK_ID).astype(np.int64), st.offsets[:-1])
            pq.write_table(pa.table({
                "session_id": pa.array(session_ids), "client": pa.array(owner_s.astype(np.int8)), "n_unk": pa.array(n_unk.astype(np.int32)),
                "events": pa.ListArray.from_arrays(pa.array(st.offsets.astype(np.int32)), pa.array(ev_sorted)),
            }), out / f"{key_name}.parquet", compression="zstd")
            json.dump({"vocab_size": final_stats["vocab_size"], "id_count": final_stats["id_count"], "client_count": K,
                       "local_templates": rec["local_templates"], "digest_id": final_G, "protocol": a.final,
                       **({"message_id": final_stats["message_id"]} if a.final in ("V3", "V4") else {})}, open(out / f"{key_name}_vocab.json", "w", encoding="utf-8"))

            if seed == 0:
                for k in range(K):
                    name = f"C{k + 1}" if scen != "natural" else (f"Natural {k + 1}" if d != "BGL" else (f"R{k}x row" if k < 8 else "No location"))
                    te = cnt[2, k]
                    fed_unk = float(te[final_tab[k] == UNK_ID].sum() / max(te.sum(), 1))
                    cen_unk = float(te[central_of_uid == UNK_ID].sum() / max(te.sum(), 1))
                    shared = float(np.mean([n_holders[dg] >= 2 for dg in dsets[k]]))
                    rows_client.append([d, SCEN_LABEL[scen], name, fmt_int(cnt[0, k].sum()), parsers[k].drain.num_templates, pct(100 * shared, 1) + "%",
                                        pct(100 * fed_unk) + "%", pct(100 * cen_unk) + "%"])
            print(f"[{d}] {key_name}: K={K} vocabulary {final_stats['vocab_size']} (V0 {rec['variant']['V0']['vocab']}, V1 {rec['variant']['V1']['vocab']}) "
                  f"inconsistent {100 * rec['variant']['V0']['inconsistent_lines']:.2f}% → {100 * rec['variant']['V1']['inconsistent_lines']:.2f}% → {100 * rec['variant']['V2']['inconsistent_lines']:.2f}% "
                  f"→ V3 {100 * rec['variant']['V3']['inconsistent_lines']:.2f}% (split {100 * rec['variant']['V3']['split_lines']:.2f}%, merged {100 * rec['variant']['V3']['merged_lines']:.2f}%) "
                  f"· test UNK V2 {100 * rec['variant']['V2']['unk_with_fallback'].get('test', 0):.2f}% V4 {100 * rec['variant']['V4']['unk_with_fallback'].get('test', 0):.2f}% ({time.time() - t0:.0f} s)", flush=True)

        # ── summary tables
        for scen, recs in per_scen.items():
            ms = lambda f, nd=2, mult=1.0: (pct(mult * float(np.mean([f(r) for r in recs])), nd) + (" ± " + pct(mult * float(np.std([f(r) for r in recs])), nd) if len(recs) > 1 else ""))
            res = {"K": recs[0]["K"], "variant": {}}
            for v, vname in VARIANTS:
                g = lambda r, v=v: r["variant"][v]
                rows_var.append([d, SCEN_LABEL[scen], f"{v} · {vname}", ms(lambda r: g(r)["vocab"], 1), ms(lambda r: g(r)["inconsistent_lines"], 2, 100), ms(lambda r: g(r)["split_lines"], 2, 100),
                                 ms(lambda r: g(r)["merged_lines"], 2, 100), ms(lambda r: g(r)["unk_no_fallback"].get("test", 0), 2, 100), ms(lambda r: g(r)["unk_with_fallback"].get("test", 0), 2, 100)])
                res["variant"][v] = {k: float(np.mean([g(r)[k] for r in recs])) for k in ("vocab", "inconsistent_lines", "split_lines", "merged_lines")}
                res["variant"][v]["unk_test_no_fallback"] = float(np.mean([g(r)["unk_no_fallback"].get("test", 0) for r in recs]))
                res["variant"][v]["unk_test_with_fallback"] = float(np.mean([g(r)["unk_with_fallback"].get("test", 0) for r in recs]))
            f2 = lambda r: r["variant"][a.final]
            row = [d, SCEN_LABEL[scen], recs[0]["K"], len(recs), ms(lambda r: np.mean(r["local_templates"]), 1),
                   f"{min(min(r['local_templates']) for r in recs)}–{max(max(r['local_templates']) for r in recs)}",
                   ms(lambda r: f2(r)["vocab"], 1), central_vocab, ms(lambda r: r["shared_fraction"], 1, 100), ms(lambda r: r["all_clients_fraction"], 1, 100),
                   ms(lambda r: r["jaccard_mean"], 2), ms(lambda r: r["variant"]["V2"]["reconciled"], 1), ms(lambda r: f2(r)["inconsistent_lines"], 2, 100),
                   ms(lambda r: f2(r)["unk_with_fallback"].get("validation", 0), 2, 100), ms(lambda r: f2(r)["unk_with_fallback"].get("test", 0), 2, 100), pct(100 * central_unk["test"]) + "%"]
            if "drift" in central_unk:
                row += [ms(lambda r: f2(r)["unk_with_fallback"].get("drift", 0), 2, 100), pct(100 * central_unk["drift"]) + "%"]
            else:
                row += ["none", "none"]
            row += [ms(lambda r: r["bytes"]["total"] / 1024, 1)]
            rows_sum.append(row)
            res.update({"local_templates_mean": float(np.mean([np.mean(r["local_templates"]) for r in recs])), "shared_fraction": float(np.mean([r["shared_fraction"] for r in recs])),
                        "bytes_kb": float(np.mean([r["bytes"]["total"] for r in recs]) / 1024),
                        "unk_drift_with_fallback": float(np.mean([f2(r)["unk_with_fallback"].get("drift", 0) for r in recs]))})
            results[d]["scenarios"][scen] = res
        json.dump(results[d], open(out / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    pd.DataFrame(rows_var, columns=["Dataset", "Scenario", "Protocol variant", "Global vocabulary size", "Training lines with inconsistent ids (%)", "Lines whose centralized event is split (%)",
                                    "Lines whose centralized events are merged (%)", "Test UNK (%), without fallback matching", "Test UNK (%), with fallback matching"]).to_csv(T / f"{PFX}protocol_variants.csv", index=False)
    pd.DataFrame(rows_sum, columns=["Dataset", "Scenario", "Clients (K)", "Seeds", "Local templates per client", "Local templates (min–max)", "Global vocabulary size", "Centralized vocabulary size",
                                    "Digests at ≥ 2 clients (%)", "Digests at all clients (%)", "Mean Jaccard", "Reconciled digests", "Training lines with inconsistent ids (%)",
                                    "Validation UNK (%)", "Test UNK (%)", "Centralized test UNK", "Drift slice UNK (%)", "Centralized drift UNK", "Vocabulary setup traffic (KB)"]
                 ).to_csv(T / f"{PFX}federated_drain_statistics.csv", index=False)
    pd.DataFrame(rows_client, columns=["Dataset", "Scenario", "Client", "Training lines", "Local templates", "Share of digests also present at another client", "Test UNK (federated)", "Test UNK (centralized)"]
                 ).to_csv(T / f"{PFX}client_table.csv", index=False)
    print(open(T / f"{PFX}protocol_variants.csv", encoding="utf-8").read())


if __name__ == "__main__":
    main()
