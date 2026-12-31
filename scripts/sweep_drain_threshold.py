"""Sweep of the Drain similarity threshold (st).

HDFS: cluster purity against the 29 reference templates of Loghub (are different reference
      events merged into one cluster?) and fragmentation (into how many clusters is one
      reference event split?).
BGL : number of templates and label mixing (alert and normal lines in the same cluster).

Usage : python scripts/sweep_drain_threshold.py
Output: outputs/tables/drain_threshold_sweep_{hdfs,bgl}.csv
"""

from __future__ import annotations

import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fllog.parsing import DrainParser  # noqa: E402
from fllog.paths import TABLE_DIR, PROCESSED_DIR, RAW_LOG_DIR, ensure_dirs  # noqa: E402

GRID = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def loghub_hdfs_templates() -> list[tuple[str, str, re.Pattern, int]]:
    path = RAW_LOG_DIR / "HDFS_extracted" / "preprocessed" / "HDFS.log_templates.csv"
    out = []
    for row in csv.DictReader(open(path, encoding="utf-8")):
        parts = row["EventTemplate"].split("[*]")
        rx = re.compile("^" + ".*".join(re.escape(p) for p in parts) + "$", re.S)
        out.append((row["EventId"], row["EventTemplate"], rx, sum(len(p) for p in parts)))
    return out


def map_to_loghub(content: str, refs) -> str:
    """The most specific Loghub template (longest fixed text) that matches the content."""
    hits = [(lit, eid) for eid, _, rx, lit in refs if rx.match(content)]
    return max(hits)[1] if hits else "NONE"


def cluster(uniques: pd.DataFrame, sim_th: float) -> tuple[list, DrainParser]:
    d = DrainParser(depth=4, sim_th=sim_th).fit(uniques["masked_message"])
    return [d.match(m) for m in uniques["masked_message"]], d


def sweep_hdfs() -> pd.DataFrame:
    u = pd.read_csv(PROCESSED_DIR / "HDFS" / "reference" / "unique_messages.csv", keep_default_na=False)
    refs = loghub_hdfs_templates()
    u["loghub"] = [map_to_loghub(c, refs) for c in u["example_content"]]
    assert (u["loghub"] != "NONE").all(), u[u["loghub"] == "NONE"]
    total = u["line_count"].sum()
    rows = []
    for st in GRID:
        ev, d = cluster(u, st)
        u["ev"] = ev
        impure, impure_lines, merged = 0, 0, []
        for e, g in u.groupby("ev"):
            by = g.groupby("loghub")["line_count"].sum()
            if len(by) > 1:
                impure += 1
                impure_lines += int(by.sum() - by.max())
                merged.append("+".join(sorted(by.index, key=lambda x: int(x[1:]))))
        frag = int((u.groupby("loghub")["ev"].nunique() > 1).sum())
        rows.append({
            "st": st, "template_count": d.num_templates, "loghub_event_count": u["loghub"].nunique(),
            "mixed_cluster_count": impure, "wrongly_merged_lines": impure_lines,
            "wrongly_merged_lines_pct": round(100 * impure_lines / total, 4),
            "merged_loghub_events": "; ".join(merged) if merged else "none",
            "fragmented_loghub_events": frag,
        })
    return pd.DataFrame(rows), u


def sweep_bgl() -> pd.DataFrame:
    u = pd.read_csv(PROCESSED_DIR / "BGL" / "reference" / "unique_messages.csv", keep_default_na=False)
    total = u["line_count"].sum()
    total_alert = u["alert_line_count"].sum()
    # baseline: lines whose label is mixed even within the same masked message (independent of Drain)
    floor = int((u[["alert_line_count"]].assign(n=u["line_count"] - u["alert_line_count"]).min(axis=1)).sum())
    rows = []
    for st in GRID:
        ev, d = cluster(u, st)
        u["ev"] = ev
        g = u.groupby("ev")[["line_count", "alert_line_count"]].sum()
        normal = g["line_count"] - g["alert_line_count"]
        mixed = (g["alert_line_count"] > 0) & (normal > 0)
        minority = int(pd.concat([g["alert_line_count"], normal], axis=1).min(axis=1).sum())
        top10 = g["line_count"].sort_values(ascending=False).head(10).sum()
        rows.append({
            "st": st, "template_count": d.num_templates, "single_line_templates": int((g["line_count"] == 1).sum()),
            "templates_with_alert": int((g["alert_line_count"] > 0).sum()), "mixed_templates": int(mixed.sum()),
            "mixed_minority_lines": minority, "mixed_minority_pct": round(100 * minority / total, 4),
            "baseline_minority_lines": floor, "top10_template_share_pct": round(100 * top10 / total, 2),
        })
    return pd.DataFrame(rows), u


if __name__ == "__main__":
    ensure_dirs()
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
    h, uh = sweep_hdfs()
    print(h.to_string(index=False))
    h.to_csv(TABLE_DIR / "drain_threshold_sweep_hdfs.csv", index=False)
    b, ub = sweep_bgl()
    print(b.to_string(index=False))
    b.to_csv(TABLE_DIR / "drain_threshold_sweep_bgl.csv", index=False)
