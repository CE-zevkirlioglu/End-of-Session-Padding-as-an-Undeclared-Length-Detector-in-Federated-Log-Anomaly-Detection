"""Sessionization, label assignment, splitting, and Drain trained on the training split only.

Usage:
    python scripts/build_sessions.py --dataset HDFS
    python scripts/build_sessions.py --dataset BGL

Input : data/processed/<DATASET>/reference/  (output of parse_logs.py)
Output: data/processed/<DATASET>/sessions/
    sessions.parquet   id, label, split, length and event id sequence per session
    vocab.csv          event vocabulary learned from the training split only (PAD = 0, UNK = 1)
    summary.json       counts and validation results
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import calendar
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sweep_drain_threshold import loghub_hdfs_templates, map_to_loghub  # noqa: E402
from fllog.config import load_config  # noqa: E402
from fllog.parsing import UNK_ID  # noqa: E402
from fllog.paths import HDFS_LABELS, PROCESSED_DIR, RAW_LOG_DIR  # noqa: E402
from fllog.seed import make_rng  # noqa: E402
from fllog.sessions import (  # noqa: E402
    SPLITS, fit_drain_on_train, group_by_key, period_split, reorder_groups, stratified_split,
)


def iso(epoch: int) -> str:
    return datetime.fromtimestamp(int(epoch), tz=timezone.utc).strftime("%Y-%m-%d %H:%M")


def finish(dataset, out_dir, cfg, uniq, uid, line_idx, offsets, split, label, extra_cols, summary):
    """Shared final part: Drain on the training split, event sequences, vocabulary, parquet and summary."""
    lengths = np.diff(offsets)
    n_sess = len(lengths)
    line_split = np.repeat(split, lengths)
    uid_seq = uid[line_idx]

    # Drain on the training split only
    first_train = np.full(len(uniq), np.iinfo(np.int64).max, dtype=np.int64)
    tr = line_split == 0
    np.minimum.at(first_train, uid_seq[tr], line_idx[tr])
    first_train[first_train == np.iinfo(np.int64).max] = -1
    event_of_uid, drain = fit_drain_on_train(list(uniq["masked_message"]), first_train, cfg["parsing"]["depth"], cfg["parsing"]["sim_th"])
    events = event_of_uid[uid_seq].astype(np.int32)
    is_unk = (events == UNK_ID).astype(np.int64)
    n_unk = np.add.reduceat(is_unk, offsets[:-1]) if n_sess else np.zeros(0, dtype=np.int64)

    # vocabulary
    templates = drain.templates()
    NS = len(SPLITS)
    vocab_rows = [[0, "<PAD>"] + [0] * NS, [1, "<UNK>", *(int(is_unk[line_split == s].sum()) for s in range(NS))]]
    counts = [np.bincount(events[line_split == s], minlength=max(templates) + 1) for s in range(NS)]
    for ev in sorted(templates):
        vocab_rows.append([ev, templates[ev], *(int(c[ev]) for c in counts)])
    with open(out_dir / "vocab.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["event_id", "template"] + [f"{name}_lines" for name in SPLITS])
        w.writerows(vocab_rows)

    # session table
    cols = dict(extra_cols)
    cols.update({
        "label": pa.array(label.astype(np.int8)),
        "split": pa.DictionaryArray.from_arrays(pa.array(split.astype(np.int8)), pa.array(list(SPLITS))),
        "length": pa.array(lengths.astype(np.int32)),
        "n_unk": pa.array(n_unk.astype(np.int32)),
        "events": pa.ListArray.from_arrays(pa.array(offsets.astype(np.int32)), pa.array(events)),
    })
    pq.write_table(pa.table(cols), out_dir / "sessions.parquet", compression="zstd")

    # summary
    per_split = {}
    for s, name in enumerate(SPLITS):
        m = split == s
        if not m.any():
            continue
        lm = line_split == s
        per_split[name] = {
            "sessions": int(m.sum()), "normal_sessions": int((m & (label == 0)).sum()), "anomalous_sessions": int((m & (label == 1)).sum()),
            "anomalous_share_pct": round(100 * float(label[m].mean()), 3) if m.any() else 0.0,
            "lines": int(lengths[m].sum()), "line_share_pct": round(100 * float(lengths[m].sum()) / float(lengths.sum()), 2),
            "unk_lines": int(is_unk[lm].sum()), "unk_lines_pct": round(100 * float(is_unk[lm].mean()), 4) if lm.any() else 0.0,
            "sessions_with_unk": int((n_unk[m] > 0).sum()),
            "sessions_with_unk_pct": round(100 * float((n_unk[m] > 0).mean()), 3) if m.any() else 0.0,
            "normal_sessions_with_unk": int((n_unk[m & (label == 0)] > 0).sum()),
            "anomalous_sessions_with_unk": int((n_unk[m & (label == 1)] > 0).sum()),
            "seen_event_count": int(len(np.unique(events[lm]))),
        }
    seen_train = first_train >= 0
    summary.update({
        "dataset": dataset, "session_count": n_sess, "line_count": int(lengths.sum()),
        "anomalous_sessions": int(label.sum()), "anomalous_share_pct": round(100 * float(label.mean()), 3),
        "split_seed": cfg["data"]["split_seed"],
        "drain": {"depth": cfg["parsing"]["depth"], "sim_th": cfg["parsing"]["sim_th"], "train": "training split only"},
        "train_template_count": drain.num_templates, "vocab_size": drain.num_templates + 2,
        "unique_messages": int(len(uniq)), "unique_messages_seen_in_train": int(seen_train.sum()),
        "unique_messages_unseen_in_train": int((~seen_train).sum()),
        "unique_messages_unseen_in_train_matching_template": int(((~seen_train) & (event_of_uid != UNK_ID)).sum()),
        "unique_messages_unk": int((event_of_uid == UNK_ID).sum()),
        "splits": per_split,
        "length": {"min": int(lengths.min()), "median": float(np.median(lengths)), "mean": round(float(lengths.mean()), 2),
                    "p90": float(np.percentile(lengths, 90)), "p99": float(np.percentile(lengths, 99)), "max": int(lengths.max())},
        "session_file_mb": round((out_dir / "sessions.parquet").stat().st_size / 2**20, 1),
    })
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def run_hdfs(cfg) -> None:
    t0 = time.time()
    ref = PROCESSED_DIR / "HDFS" / "reference"
    out_dir = PROCESSED_DIR / "HDFS" / "sessions"
    out_dir.mkdir(parents=True, exist_ok=True)
    tbl = pq.read_table(ref / "lines.parquet", columns=["blk", "msg_uid"])
    blk = tbl["blk"].combine_chunks().flatten().to_numpy()
    uid = tbl["msg_uid"].to_numpy()
    assert len(blk) == len(uid), "Every line must contain exactly one block"
    uniq = pd.read_csv(ref / "unique_messages.csv", keep_default_na=False)

    order, starts, lengths, ublk = group_by_key(blk)
    perm = np.argsort(order[starts], kind="stable")          # sessions in order of first appearance
    line_idx, offsets = reorder_groups(order, starts, lengths, perm)
    sess_blk = ublk[perm]
    first_line = order[starts][perm]

    # labels
    lab = pd.read_csv(HDFS_LABELS)
    lab["blk"] = lab["BlockId"].str.replace("blk_", "", regex=False).astype(np.int64)
    lab_map = pd.Series((lab["Label"] == "Anomaly").astype(np.int8).to_numpy(), index=lab["blk"].to_numpy())
    label = lab_map.reindex(sess_blk).to_numpy()
    n_missing = int(np.isnan(label.astype(float)).sum())
    assert n_missing == 0, f"{n_missing} blocks have no label"
    label = label.astype(np.int8)
    n_label_only = int(len(lab) - len(sess_blk))

    # check against the Loghub traces: is the event sequence of every block identical?
    refs = loghub_hdfs_templates()
    lh_of_uid = np.array([map_to_loghub(c, refs) for c in uniq["example_content"]], dtype=object)
    seq = lh_of_uid[uid[line_idx]]
    tr = pd.read_csv(RAW_LOG_DIR / "HDFS_extracted" / "preprocessed" / "Event_traces.csv", usecols=["BlockId", "Label", "Features"])
    tr["blk"] = tr["BlockId"].str.replace("blk_", "", regex=False).astype(np.int64)
    feats = dict(zip(tr["blk"].to_numpy(), tr["Features"].to_numpy()))
    tr_label = dict(zip(tr["blk"].to_numpy(), (tr["Label"] == "Fail").to_numpy()))
    same_seq = same_len = same_label = 0
    for i, b in enumerate(sess_blk):
        mine = "[" + ",".join(seq[offsets[i]:offsets[i + 1]]) + "]"
        theirs = feats.get(int(b), "")
        same_seq += mine == theirs
        same_len += (offsets[i + 1] - offsets[i]) == (theirs.count(",") + 1 if theirs else 0)
        same_label += bool(tr_label.get(int(b), None)) == bool(label[i])
    print(f"[HDFS] Loghub trace check: sequence {same_seq:,}/{len(sess_blk):,} · length {same_len:,} · label {same_label:,} · {time.time() - t0:.0f} s", flush=True)

    split = stratified_split(label, cfg["data"]["split_fractions"], make_rng(cfg["data"]["split_seed"], "HDFS", "splitting"))
    extra = {"session_id": pa.array(sess_blk), "first_line": pa.array(first_line.astype(np.int64))}
    summary = {
        "session_definition": "Lines with the same blk_id (in log order)", "split_method": "Session level, random, stratified by label",
        "label_source": "anomaly_label.csv (block level)", "unlabelled_blocks": n_missing, "labelled_blocks_missing_from_log": n_label_only,
        "loghub_trace_check": {"blocks": int(len(sess_blk)), "identical_sequence": int(same_seq), "identical_length": int(same_len), "identical_label": int(same_label)},
        "split_ratios": cfg["data"]["split_fractions"],
    }
    finish("HDFS", out_dir, cfg, uniq, uid, line_idx, offsets, split, label, extra, summary)
    print(f"[HDFS] total {time.time() - t0:.0f} s")


def run_bgl(cfg, D: str = "BGL") -> None:
    """Time-window sessionization (BGL and Thunderbird): session = (node group, fixed window)."""
    t0 = time.time()
    pre = {"BGL": "bgl", "Thunderbird": "tbird"}[D]
    ref = PROCESSED_DIR / D / "reference"
    out_dir = PROCESSED_DIR / D / "sessions"
    out_dir.mkdir(parents=True, exist_ok=True)
    tbl = pq.read_table(ref / "lines.parquet", columns=["alert", "epoch", "node", "msg_uid"])
    alert = tbl["alert"].to_numpy(zero_copy_only=False).astype(np.int64)
    epoch = tbl["epoch"].to_numpy()
    uid = tbl["msg_uid"].to_numpy()
    node = tbl["node"].combine_chunks()
    node_names = node.dictionary.to_pylist()
    node_codes = node.indices.to_numpy()
    uniq = pd.read_csv(ref / "unique_messages.csv", keep_default_na=False)
    assert (np.diff(epoch) >= 0).all(), "Lines must be in time order"

    if D == "BGL":
        # rack: the Rxx at the start of the node name; nodes without rack information (NULL, UNKNOWN_LOCATION, -) go to OTHER
        group = cfg["data"]["bgl_group"]
        pat = {"rack": r"^(R\d\d)", "midplane": r"^(R\d\d-M\d)"}.get(group)
        def grp(name: str) -> str:
            if pat is None:
                return "ALL"
            m = re.match(pat, name)
            return m.group(1) if m else "OTHER"
    else:
        # Thunderbird: compute nodes (an/bn/cn/dn/en + number) in consecutive groups of gs; other nodes by name prefix
        gs = cfg["data"]["tbird_group_size"]
        group = f"node group ({gs} consecutive nodes)"
        def grp(name: str) -> str:
            m = re.match(r"^([a-e]n)(\d+)$", name)
            if m:
                return f"{m.group(1)}-{int(m.group(2)) // gs:03d}"
            m = re.match(r"^([A-Za-z][A-Za-z\-]*?)\d*$", name)
            return f"y-{m.group(1)}" if m else "OTHER"
    grp_of_node = [grp(n) for n in node_names]
    groups = sorted(set(grp_of_node) - {"OTHER"}) + (["OTHER"] if "OTHER" in grp_of_node else [])
    code_of_group = {g: i for i, g in enumerate(groups)}
    line_group = np.array([code_of_group[g] for g in grp_of_node], dtype=np.int64)[node_codes]

    hours = cfg["data"][f"{pre}_window_hours"]
    win_sec = int(round(hours * 3600))                      # can also be a fraction of an hour (e.g. 0.25 = 15 minutes)
    assert win_sec > 0 and abs(win_sec - hours * 3600) < 1e-6, "The window must be a whole number of seconds"
    win_text = f"{hours}-hour" if float(hours).is_integer() else f"{win_sec // 60}-minute"
    t_first = int(epoch[0])
    window = (epoch - t_first) // win_sec
    assert len(groups) < 1000
    key = window * 1000 + line_group                         # sort: window first, then rack
    order, starts, lengths, ukey = group_by_key(key)
    np.save(out_dir / "line_session.npy", np.searchsorted(ukey, key).astype(np.int32))   # line → session position (for federated_drain.py)
    perm = np.arange(len(ukey))
    line_idx, offsets = reorder_groups(order, starts, lengths, perm)
    sess_window = (ukey // 1000).astype(np.int64)
    sess_group = (ukey % 1000).astype(np.int64)
    n_alert = np.add.reduceat(alert[line_idx], offsets[:-1])
    label = (n_alert > 0).astype(np.int8)

    drift_start = cfg["data"].get(f"{pre}_drift_start")
    if drift_start:
        y, mo, da = (int(v) for v in drift_start.split("-"))
        drift_epoch = calendar.timegm((y, mo, da, 0, 0, 0))
        w_drift = int(-(-(drift_epoch - t_first) // win_sec))          # first window that starts after the drift date
    else:
        w_drift = None
    split, w_test = period_split(sess_window, lengths, label, cfg["data"][f"{pre}_period_fraction"], cfg["data"][f"{pre}_val_within_period"],
                                 w_drift, make_rng(cfg["data"]["split_seed"], D, "splitting"))
    extra = {
        "session_id": pa.array(np.arange(len(ukey), dtype=np.int64)),
        "group": pa.DictionaryArray.from_arrays(pa.array(sess_group.astype(np.int32)), pa.array(groups)),
        "window": pa.array(sess_window.astype(np.int32)),
        "window_start_epoch": pa.array(t_first + sess_window * win_sec),
        "n_alert_lines": pa.array(n_alert.astype(np.int32)),
    }
    summary = {
        "session_definition": f"({group}, {win_text} fixed window); windows do not overlap",
        "split_method": "Chronological: training period (validation drawn at random within it) → test → drift slice",
        "train_period_line_share": cfg["data"][f"{pre}_period_fraction"], "in_period_validation_ratio": cfg["data"][f"{pre}_val_within_period"],
        "drift_start_date": drift_start,
        "label_source": "Line label; a session is anomalous if it has at least one alert line",
        "group_count": len(groups), "lines_without_rack_info": int((line_group == code_of_group.get("OTHER", -1)).sum()),
        "window_hours": hours, "window_count": int(len(np.unique(sess_window))),
        "first_time": iso(epoch[0]), "last_time": iso(epoch[-1]),
        "test_start": iso(t_first + w_test * win_sec), "drift_start": iso(t_first + w_drift * win_sec) if w_drift is not None else None,
        "test_first_window": w_test, "drift_first_window": w_drift,
        "alert_lines": int(alert.sum()),
    }
    finish(D, out_dir, cfg, uniq, uid, line_idx, offsets, split, label, extra, summary)
    print(f"[{D}] total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["HDFS", "BGL", "Thunderbird"])
    a = ap.parse_args()
    cfg = load_config()
    if a.dataset == "HDFS":
        run_hdfs(cfg)
    else:
        run_bgl(cfg, a.dataset)
