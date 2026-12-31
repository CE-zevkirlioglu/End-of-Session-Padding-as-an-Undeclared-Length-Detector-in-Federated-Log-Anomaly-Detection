"""Fixed paths inside the project. All scripts take paths from here; no absolute path is written."""

from __future__ import annotations

from pathlib import Path

# repository root
CODES_DIR = Path(__file__).resolve().parents[2]

CONFIG_DIR = CODES_DIR / "configs"
DATA_DIR = CODES_DIR / "data"
RAW_LOG_DIR = DATA_DIR / "tmp"          # full raw logs unpacked from Zenodo
PROCESSED_DIR = DATA_DIR / "processed"  # parsed and processed data
RESULTS_DIR = CODES_DIR / "results"     # run outputs (one directory per run)

# Directory where the report scripts write tables and figures.
OUTPUT_DIR = CODES_DIR / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"

RAW_LOGS = {
    "HDFS": RAW_LOG_DIR / "HDFS_extracted" / "HDFS.log",
    "BGL": RAW_LOG_DIR / "BGL_extracted" / "BGL.log",
    "Thunderbird": RAW_LOG_DIR / "Thunderbird_extracted" / "Thunderbird_20M.log",   # first 20 million lines of the full log
}
HDFS_LABELS = RAW_LOG_DIR / "HDFS_extracted" / "preprocessed" / "anomaly_label.csv"


def ensure_dirs() -> None:
    """Creates the output directories (leaves existing ones untouched)."""
    for d in (PROCESSED_DIR, RESULTS_DIR, FIGURE_DIR, TABLE_DIR):
        d.mkdir(parents=True, exist_ok=True)
