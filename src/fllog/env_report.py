"""Produces the table of software and hardware versions.

Usage : python -m fllog.env_report
Output: outputs/tables/software_hardware_versions.csv (+ .md)
"""

from __future__ import annotations

import csv
import platform
import subprocess
import sys
from importlib import metadata

from .paths import TABLE_DIR, ensure_dirs

PACKAGES = [
    ("PyTorch", "torch", "Model and training"),
    ("Flower (flwr)", "flwr", "Federated learning simulation"),
    ("Ray", "ray", "Flower simulation backend"),
    ("drain3", "drain3", "Log parsing (Drain)"),
    ("NumPy", "numpy", "Numerical operations, Dirichlet partition"),
    ("pandas", "pandas", "Table operations"),
    ("pyarrow", "pyarrow", "Parquet reading/writing"),
    ("scikit-learn", "scikit-learn", "k-means, metrics"),
    ("SciPy", "scipy", "Statistical tests (Wilcoxon)"),
    ("Matplotlib", "matplotlib", "Figures"),
    ("PyYAML", "pyyaml", "Configuration files"),
    ("pytest", "pytest", "Unit tests"),
]


def _sysctl(key: str) -> str:
    try:
        return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return ""


def collect() -> list[tuple[str, str, str, str]]:
    """Returns (Group, Component, Version/Value, Use) rows."""
    import torch

    rows: list[tuple[str, str, str, str]] = []
    chip = _sysctl("machdep.cpu.brand_string") or platform.processor()
    mem = _sysctl("hw.memsize")
    cores = _sysctl("hw.ncpu")
    rows.append(("Hardware", "Processor", chip, f"{cores} cores" if cores else ""))
    if mem:
        rows.append(("Hardware", "Memory", f"{int(mem) / 2**30:.0f} GB", "Unified memory (CPU + GPU)"))
    if torch.cuda.is_available():
        accel = "CUDA: " + torch.cuda.get_device_name(0)
    elif torch.backends.mps.is_available():
        accel = "Apple MPS (Metal)"
    else:
        accel = "None (CPU)"
    rows.append(("Hardware", "Accelerator", accel, "PyTorch device"))
    rows.append(("Software", "Operating system", f"{platform.system()} {platform.release()} ({platform.machine()})", ""))
    rows.append(("Software", "Python", sys.version.split()[0], "virtual environment"))
    for label, dist, use in PACKAGES:
        try:
            ver = metadata.version(dist)
        except metadata.PackageNotFoundError:
            ver = "not installed"
        rows.append(("Package", label, ver, use))
    return rows


def main() -> None:
    ensure_dirs()
    rows = collect()
    header = ("Group", "Component", "Version / Value", "Use")
    stem = TABLE_DIR / "software_hardware_versions"
    with open(stem.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    with open(stem.with_suffix(".md"), "w", encoding="utf-8") as f:
        f.write("| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n")
        for r in rows:
            f.write("| " + " | ".join(r) + " |\n")
    for r in rows:
        print(" · ".join(x for x in r if x))
    print("Saved:", stem.with_suffix(".csv"))


if __name__ == "__main__":
    main()
