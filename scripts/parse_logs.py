"""Parsing of the full log (centralized reference).

Usage:
    python scripts/parse_logs.py --dataset HDFS
    python scripts/parse_logs.py --dataset BGL --sim-th 0.5 --limit 300000

Output (data/processed/<DATASET>/reference[_suffix]/):
    lines.parquet      header fields and event id per line (plus block ids for HDFS)
    templates.csv      event id, template, frequency, example raw content
    summary.json       counts, settings, timings

Method: the content of every line is masked. The unique masked messages are given to Drain in
order of first appearance (training), then every unique message is matched to a template of
the final model, so the same message always receives the same event id. This script uses all
of the data and therefore serves only as a reference and for statistics. The parsing used for
modelling is trained on the training split only (build_sessions.py) and is done locally on the
clients (federated_drain.py).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from array import array
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fllog.config import load_config  # noqa: E402
from fllog.parsing import (  # noqa: E402
    LINE_PARSERS, UNK_ID, DrainParser, hdfs_block_ids, mask_content, parse_hdfs_line,
)
from fllog.paths import PROCESSED_DIR, RAW_LOGS  # noqa: E402


class Codes:
    """Text → small integer code (for a parquet dictionary column)."""

    def __init__(self):
        self.index: dict[str, int] = {}
        self.codes = array("i")

    def add(self, value: str) -> None:
        code = self.index.get(value)
        if code is None:
            code = self.index[value] = len(self.index)
        self.codes.append(code)

    def to_arrow(self) -> pa.Array:
        return pa.DictionaryArray.from_arrays(pa.array(self.codes, type=pa.int32()), pa.array(list(self.index), type=pa.string()))


def run(dataset: str, depth: int, sim_th: float, limit: int | None, tag: str) -> dict:
    t0 = time.time()
    src = RAW_LOGS[dataset]
    out_dir = PROCESSED_DIR / dataset / ("reference" + (f"_{tag}" if tag else ""))
    out_dir.mkdir(parents=True, exist_ok=True)

    uid_of: dict[str, int] = {}       # masked message → unique number (order of first appearance)
    example: list[str] = []           # unique number → example raw content
    uids = array("i")
    n_lines = n_bad = 0

    if dataset == "HDFS":
        date, tm, pid = array("i"), array("i"), array("i")
        level, comp = Codes(), Codes()
        blk_values, blk_offsets = array("q"), array("i", [0])
        n_noblk = n_multiblk = 0
    else:
        epoch = array("q")
        label, node, typ, comp, level = Codes(), Codes(), Codes(), Codes(), Codes()

    with open(src, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if limit is not None and n_lines >= limit:
                break
            n_lines += 1
            if dataset == "HDFS":
                p = parse_hdfs_line(line)
                if p is None:
                    n_bad += 1
                    continue
                date.append(p.date); tm.append(p.time); pid.append(p.pid)
                level.add(p.level); comp.add(p.component)
                blks = hdfs_block_ids(p.content)
                if not blks:
                    n_noblk += 1
                elif len(blks) > 1:
                    n_multiblk += 1
                blk_values.extend(blks)
                blk_offsets.append(len(blk_values))
            else:
                p = LINE_PARSERS[dataset](line)
                if p is None:
                    n_bad += 1
                    continue
                epoch.append(p.epoch)
                label.add(p.label); node.add(p.node); typ.add(p.type); comp.add(p.component); level.add(p.level)
            masked = mask_content(dataset, p.content)
            u = uid_of.get(masked)
            if u is None:
                u = uid_of[masked] = len(uid_of)
                example.append(p.content)
            uids.append(u)
            if n_lines % 1_000_000 == 0:
                print(f"[{dataset}] {n_lines:,} lines · {len(uid_of):,} unique messages · {time.time() - t0:.0f} s", flush=True)
    t_read = time.time() - t0

    # Drain: train on the unique messages, then match every unique message against the final model
    t1 = time.time()
    unique_msgs = list(uid_of)
    drain = DrainParser(depth=depth, sim_th=sim_th).fit(unique_msgs)
    uid_event = array("i")
    n_unmatched_unique = 0
    for msg in unique_msgs:
        ev = drain.match(msg)
        if ev is None:
            ev = UNK_ID
            n_unmatched_unique += 1
        uid_event.append(ev)
    t_drain = time.time() - t1

    event_ids = array("i", (uid_event[u] for u in uids))
    counts = Counter(event_ids)
    n_parsed = len(event_ids)

    # line table
    if dataset == "HDFS":
        blk = pa.ListArray.from_arrays(pa.array(blk_offsets, type=pa.int32()), pa.array(blk_values, type=pa.int64()))
        table = pa.table({
            "date": pa.array(date, type=pa.int32()), "time": pa.array(tm, type=pa.int32()), "pid": pa.array(pid, type=pa.int32()),
            "level": level.to_arrow(), "component": comp.to_arrow(),
            "msg_uid": pa.array(uids, type=pa.int32()), "event_id": pa.array(event_ids, type=pa.int32()), "blk": blk,
        })
    else:
        lab = label.to_arrow()
        table = pa.table({
            "label": lab, "alert": pa.array([c != label.index.get("-", -1) for c in label.codes], type=pa.bool_()),
            "epoch": pa.array(epoch, type=pa.int64()), "node": node.to_arrow(), "type": typ.to_arrow(),
            "component": comp.to_arrow(), "level": level.to_arrow(),
            "msg_uid": pa.array(uids, type=pa.int32()), "event_id": pa.array(event_ids, type=pa.int32()),
        })
    pq.write_table(table, out_dir / "lines.parquet", compression="zstd")

    # unique masked messages (for the threshold sweep and the later scripts)
    uid_count = Counter(uids)
    uid_alert: Counter = Counter()
    if dataset != "HDFS":
        normal_code = label.index.get("-", -1)
        for u, c in zip(uids, label.codes):
            if c != normal_code:
                uid_alert[u] += 1
    with open(out_dir / "unique_messages.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["msg_uid", "masked_message", "line_count", "alert_line_count", "event_id", "example_content"])
        for u, msg in enumerate(unique_msgs):
            w.writerow([u, msg, uid_count[u], uid_alert[u], uid_event[u], example[u]])

    # template table
    templates = drain.templates()
    first_uid: dict[int, int] = {}
    n_unique_of: Counter = Counter()
    for u, ev in enumerate(uid_event):
        first_uid.setdefault(ev, u)
        n_unique_of[ev] += 1
    alert_of: Counter = Counter()
    if dataset != "HDFS":
        normal_code = label.index.get("-", -1)
        for ev, c in zip(event_ids, label.codes):
            if c != normal_code:
                alert_of[ev] += 1
    rows = []
    cum = 0
    for rank, (ev, cnt) in enumerate(counts.most_common(), start=1):
        cum += cnt
        row = {
            "rank": rank, "event_id": ev, "template": templates.get(ev, "<UNK>"), "line_count": cnt,
            "share_pct": round(100 * cnt / n_parsed, 4), "cumulative_share_pct": round(100 * cum / n_parsed, 4),
            "unique_message_count": n_unique_of[ev], "example_content": example[first_uid[ev]],
        }
        if dataset != "HDFS":
            row["alert_line_count"] = alert_of[ev]
        rows.append(row)
    with open(out_dir / "templates.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    summary = {
        "dataset": dataset, "source": str(src), "limit": limit,
        "drain": {"depth": depth, "sim_th": sim_th, "max_children": 100, "parametrize_numeric_tokens": True},
        "line_count": n_lines, "malformed_lines": n_bad, "parsed_lines": n_parsed,
        "unique_masked_messages": len(unique_msgs), "template_count": drain.num_templates,
        "used_template_count": len([e for e in counts if e != UNK_ID]),
        "unmatched_unique_messages": n_unmatched_unique, "unmatched_lines": counts.get(UNK_ID, 0),
        "single_line_template_count": sum(1 for c in counts.values() if c == 1),
        "top10_template_share_pct": round(100 * sum(c for _, c in counts.most_common(10)) / n_parsed, 2),
        "time_read_mask_s": round(t_read, 1), "time_drain_s": round(t_drain, 1), "time_total_s": round(time.time() - t0, 1),
        "line_file_mb": round((out_dir / "lines.parquet").stat().st_size / 2**20, 1),
    }
    if dataset == "HDFS":
        summary.update(lines_without_block=n_noblk, lines_with_multiple_blocks=n_multiblk)
    else:
        summary.update(alert_lines=sum(alert_of.values()), templates_with_alert=len(alert_of), label_kind_count=len(label.index) - 1)
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["HDFS", "BGL", "Thunderbird"])
    ap.add_argument("--depth", type=int, default=cfg["parsing"]["depth"])
    ap.add_argument("--sim-th", type=float, default=cfg["parsing"]["sim_th"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    run(a.dataset, a.depth, a.sim_th, a.limit, a.tag)
