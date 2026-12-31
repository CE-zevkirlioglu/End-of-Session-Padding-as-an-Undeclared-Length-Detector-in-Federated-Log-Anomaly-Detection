"""Log parsing: header parsing, variable masking and a Drain wrapper.

Flow:
  raw line → header fields + content → variable masking → Drain → event template / id

Drain is used in two stages:
  1. ``fit``  : templates are learned only from the given (training) messages.
  2. ``match``: every message is assigned to a template of the final model. A message that matches no
     template returns ``None`` and the caller maps it to the UNK id.
This split applies directly the rule that Drain runs on training data only and test templates map to UNK
(which prevents data leakage), and it guarantees that the same message always gets the same event id.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional

from drain3.drain import Drain

PAD_ID = 0
UNK_ID = 1
FIRST_EVENT_ID = 2  # Drain cluster number 1 → event id 2

# ───────────────────────── header parsing ─────────────────────────


@dataclass(frozen=True)
class HdfsLine:
    date: int       # yyMMdd, e.g. 81109
    time: int       # HHmmss, e.g. 203518
    pid: int
    level: str
    component: str
    content: str


@dataclass(frozen=True)
class BglLine:
    label: str      # "-" is normal; otherwise an alert label (e.g. KERNDTLB)
    epoch: int      # seconds
    node: str
    type: str       # RAS …
    component: str  # KERNEL, APP …
    level: str      # INFO, FATAL …
    content: str


def parse_hdfs_line(line: str) -> Optional[HdfsLine]:
    """``<Date> <Time> <Pid> <Level> <Component>: <Content>``"""
    parts = line.rstrip("\n").split(" ", 4)
    if len(parts) < 5:
        return None
    comp, sep, content = parts[4].partition(": ")
    if not sep:
        return None
    try:
        return HdfsLine(int(parts[0]), int(parts[1]), int(parts[2]), parts[3], comp, content)
    except ValueError:
        return None


def parse_bgl_line(line: str) -> Optional[BglLine]:
    """``<Label> <Timestamp> <Date> <Node> <Time> <NodeRepeat> <Type> <Component> <Level> <Content>``"""
    parts = line.rstrip("\n").split(" ", 9)
    if len(parts) < 9:
        return None
    try:
        epoch = int(parts[1])
    except ValueError:
        return None
    content = parts[9] if len(parts) == 10 else ""
    return BglLine(parts[0], epoch, parts[3], parts[6], parts[7], parts[8], content)


_PID_RE = re.compile(r"\[\d+\]$")


def parse_tbird_line(line: str) -> Optional[BglLine]:
    """Thunderbird: ``<Label> <Timestamp> <Date> <Node> <Month> <Day> <Time> <Location> <Component>[<Pid>]: <Content>``.

    Parsed into the same fields as BGL (no type and level). The component name, without the process number,
    is prepended to the content, so the same message produced by different services counts as separate events.
    """
    parts = line.rstrip("\n").split(" ", 8)
    if len(parts) < 9:
        return None
    try:
        epoch = int(parts[1])
    except ValueError:
        return None
    comp, sep, msg = parts[8].partition(": ")
    if not sep:
        comp, msg = "", parts[8]
    comp = _PID_RE.sub("", comp)
    return BglLine(parts[0], epoch, parts[3], "", comp, "", f"{comp}: {msg}" if comp else msg)


LINE_PARSERS = {"BGL": parse_bgl_line, "Thunderbird": parse_tbird_line}


# ───────────────────────── variable masking ─────────────────────────
# Order matters: the most specific patterns first (block id, IP), generic numbers last.

_NUM = r"(?<![\w.<])[-+]?\d+(?:\.\d+)?(?![\w>])"

_HDFS_MASKS = [
    (re.compile(r"blk_-?\d+"), "<BLK>"),
    (re.compile(r"/?(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?"), "<IP>"),
    (re.compile(r"(?:/[\w.\-$<>]+){2,}/?"), "<PATH>"),
    (re.compile(_NUM), "<NUM>"),
]

_BGL_MASKS = [
    (re.compile(r"core\.\d+"), "<CORE>"),
    (re.compile(r"R\d\d-M\d-N[0-9A-F](?:-[A-Z](?::J\d\d(?:-U\d\d)?)?)?"), "<NODE>"),
    (re.compile(r"(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?"), "<IP>"),
    (re.compile(r"0x[0-9a-fA-F]+"), "<HEX>"),
    (re.compile(r"(?<![\w.])[0-9a-fA-F]{8}(?![\w.])"), "<HEX>"),
    (re.compile(r"(?:/[\w.\-<>]+){2,}/?"), "<PATH>"),
    (re.compile(_NUM), "<NUM>"),
]

_TBIRD_MASKS = [
    (re.compile(r"(?<![\w.])(?:[a-e]n\d+|[a-e]admin\d+|tbird-(?:admin|sm)\d+|[a-e]r\d+|ibr\d+|tsqe\d+)(?![\w])"), "<NODE>"),
    (re.compile(r"(?:[0-9a-fA-F]{2}:){5,}[0-9a-fA-F]{2}"), "<MAC>"),
    (re.compile(r"(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?"), "<IP>"),
    (re.compile(r"0x[0-9a-fA-F]+"), "<HEX>"),
    (re.compile(r"(?<![\w.])[0-9a-fA-F]{8,}(?![\w.])"), "<HEX>"),
    (re.compile(r"(?:/[\w.\-<>]+){2,}/?"), "<PATH>"),
    (re.compile(_NUM), "<NUM>"),
]

MASKS = {"HDFS": _HDFS_MASKS, "BGL": _BGL_MASKS, "Thunderbird": _TBIRD_MASKS}
MASK_DESCRIPTIONS = {
    "HDFS": [
        ("<BLK>", r"blk_-?\d+", "Block id"),
        ("<IP>", r"/?(\d{1,3}\.){3}\d{1,3}(:\d+)?", "IP address and port"),
        ("<PATH>", r"(/[\w.\-$<>]+){2,}/?", "File path"),
        ("<NUM>", _NUM, "Standalone number"),
    ],
    "BGL": [
        ("<CORE>", r"core\.\d+", "Core dump file"),
        ("<NODE>", r"R\d\d-M\d-N[0-9A-F](-[A-Z](:J\d\d(-U\d\d)?)?)?", "Node location"),
        ("<IP>", r"(\d{1,3}\.){3}\d{1,3}(:\d+)?", "IP address and port"),
        ("<HEX>", r"0x[0-9a-fA-F]+ and 8-digit hexadecimal word", "Memory address, register value"),
        ("<PATH>", r"(/[\w.\-<>]+){2,}/?", "File path"),
        ("<NUM>", _NUM, "Standalone number"),
    ],
}

_BLK_RE = re.compile(r"blk_(-?\d+)")


def mask_content(dataset: str, content: str) -> str:
    """Replaces the variable parts of the content with named masks."""
    for rx, token in MASKS[dataset]:
        content = rx.sub(token, content)
    return content


def hdfs_block_ids(content: str) -> list[int]:
    """Block ids in the line (numeric part), without repetition, in order of occurrence."""
    seen: list[int] = []
    for m in _BLK_RE.findall(content):
        v = int(m)
        if v not in seen:
            seen.append(v)
    return seen


# ───────────────────────── Drain wrapper ─────────────────────────


class DrainParser:
    """Fit / match interface for Drain (He et al., 2017), drain3 implementation."""

    def __init__(self, depth: int = 4, sim_th: float = 0.5, max_children: int = 100):
        self.depth = depth
        self.sim_th = sim_th
        self.max_children = max_children
        self._drain = Drain(depth=depth, sim_th=sim_th, max_children=max_children, parametrize_numeric_tokens=True)

    def fit(self, messages: Iterable[str]) -> "DrainParser":
        """Learns templates from the given (masked) messages. The order affects the result."""
        add = self._drain.add_log_message
        for msg in messages:
            add(msg)
        return self

    def match(self, message: str) -> Optional[int]:
        """Matches a message against the final model; returns the event id or ``None`` (no match)."""
        cluster = self._drain.match(message)
        if cluster is None:
            return None
        return cluster.cluster_id - 1 + FIRST_EVENT_ID

    @property
    def num_templates(self) -> int:
        return len(self._drain.clusters)

    def templates(self) -> dict[int, str]:
        """Event id → template text."""
        return {c.cluster_id - 1 + FIRST_EVENT_ID: c.get_template() for c in self._drain.clusters}
