"""Data loading and feature engineering helpers for the project."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

DATASET_NAME = "fire_archive_J1V-C2_790572.csv"
NUMERIC_FEATURES = [
    "latitude", "longitude", "brightness", "scan", "track", "bright_t31",
    "acq_hour", "acq_minute", "month", "day_of_week_num", "day_of_year",
    "hour_sin", "hour_cos", "day_of_year_sin", "day_of_year_cos",
]
CATEGORICAL_FEATURES = ["confidence", "daynight"]


def find_project_root(start: str | Path | None = None) -> Path:
    """Find a directory containing dataset/ or return the current directory."""
    current = Path(start or Path.cwd()).resolve()
    for candidate in [current, *current.parents]:
        if (candidate / "dataset").is_dir():
            return candidate
    return current


def load_fire_data(path: str | Path | None = None) -> pd.DataFrame:
    """Load the source CSV and validate required columns."""
    if path is None:
        root = find_project_root()
        path = root / "dataset" / DATASET_NAME
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Copy {DATASET_NAME} into dataset/."
        )
    df = pd.read_csv(path)
    required = {
        "latitude", "longitude", "brightness", "scan", "track", "acq_date",
        "acq_time", "satellite", "instrument", "confidence", "version",
        "bright_t31", "frp", "daynight", "type",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with parsed date and clock-derived feature columns."""
    result = df.copy()
    result["acq_date"] = pd.to_datetime(result["acq_date"], errors="coerce")
    raw_time = pd.to_numeric(result["acq_time"], errors="coerce")
    hhmm = raw_time.round().astype("Int64").astype("string").str.zfill(4)
    result["acq_hour"] = pd.to_numeric(hhmm.str.slice(0, 2), errors="coerce")
    result["acq_minute"] = pd.to_numeric(