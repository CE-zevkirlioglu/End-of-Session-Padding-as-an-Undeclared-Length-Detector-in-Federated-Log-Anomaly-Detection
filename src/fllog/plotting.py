"""Shared matplotlib style for figures.

All figures use the same font, size and colour palette. The palette is colour-blind safe
(Okabe-Ito). Every figure is saved as PNG (200 dpi) and PDF (vector) under
outputs/figures.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .paths import FIGURE_DIR  # noqa: E402

COLORS = {
    "blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "red": "#D55E00",
    "purple": "#CC79A7", "sky": "#56B4E9", "yellow": "#F0E442", "black": "#222222", "gray": "#8A8F98",
}
DATASET_COLOR = {"HDFS": COLORS["blue"], "BGL": COLORS["red"]}


def apply_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": "#E3E3E3", "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.edgecolor": "#555555", "axes.linewidth": 0.8, "lines.linewidth": 1.8,
        "legend.frameon": False, "pdf.fonttype": 42,
    })


def save(fig, name: str) -> Path:
    """Saves the figure as figures/<name>.png and .pdf; returns the PNG path."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    png = FIGURE_DIR / f"{name}.png"
    fig.savefig(png)
    fig.savefig(FIGURE_DIR / f"{name}.pdf")
    plt.close(fig)
    return png


def fmt_int(n: float) -> str:
    """12345678 → '12,345,678' (thousands separator)."""
    return f"{int(round(n)):,}"
