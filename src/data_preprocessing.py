"""Data loading, inspection and preparation for the Bike Sharing DSS.

Rules followed (exam Section III):
* Target (y) is ``cnt``.
* ``casual`` and ``registered`` are NOT predictors (they sum to ``cnt`` -> target leakage).
* ``instant`` is NOT a predictor (record identifier).
* Data are sorted chronologically and split 80/20 by time (no random mixing).
* Preprocessing objects are fitted on the training partition only (inside sklearn Pipelines).
"""
from __future__ import annotations

import io
import os
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_PATH = Path(os.environ.get("BIKE_DATA_PATH", DATA_DIR / "hour.csv"))

DATASET_PAGE = "https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset"
DATASET_ZIP_URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"

TARGET = "cnt"
EXCLUDED = ["instant", "casual", "registered"]          # identifier + leakage columns
NOT_USED = ["dteday", "yr", "atemp"]                    # see README "Assumptions"

CATEGORICAL = ["season", "mnth", "hr", "weekday", "weathersit"]
NUMERIC = ["holiday", "workingday", "temp", "hum", "windspeed"]
FEATURES = CATEGORICAL + NUMERIC

# Dataset stores weather values normalised; these are the documented divisors.
TEMP_MAX_C = 41.0      # temp = t / 41      (degrees Celsius)
HUM_MAX = 100.0        # hum = h / 100      (percent)
WIND_MAX_KMH = 67.0    # windspeed = w / 67 (km/h)

SEASONS = {1: "Winter", 2: "Spring", 3: "Summer", 4: "Fall"}
WEATHER = {
    1: "Clear / few clouds",
    2: "Mist / cloudy",
    3: "Light rain / light snow / thunderstorm",
    4: "Heavy rain / ice pellets / snow + fog",
}
WEEKDAYS = {0: "Sunday", 1: "Monday", 2: "Tuesday", 3: "Wednesday",
            4: "Thursday", 5: "Friday", 6: "Saturday"}
MONTHS = {i: m for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July",
     "August", "September", "October", "November", "December"], start=1)}


def download_dataset(dest: Path = DATA_PATH) -> Path:
    """Download the UCI ZIP and extract ``hour.csv`` to ``dest``."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(DATASET_ZIP_URL, timeout=60) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        name = next(n for n in zf.namelist() if n.endswith("hour.csv"))
        dest.write_bytes(zf.read(name))
    return dest


def load_data(path: Path | None = None) -> pd.DataFrame:
    """Load hour.csv (downloading it from UCI if it is not present), sorted by time."""
    path = Path(path) if path else DATA_PATH
    if not path.exists():
        try:
            download_dataset(path)
        except Exception as exc:  # no internet, blocked host, etc.
            raise FileNotFoundError(
                f"hour.csv not found and automatic download failed ({exc}).\n"
                f"Download {DATASET_ZIP_URL} manually and copy hour.csv to {path}."
            ) from exc
    df = pd.read_csv(path, parse_dates=["dteday"])
    df["timestamp"] = df["dteday"] + pd.to_timedelta(df["hr"], unit="h")
    return df.sort_values("timestamp").reset_index(drop=True)


def inspect_data(df: pd.DataFrame) -> dict:
    """Records, columns, dtypes and missing values (Task 2, item 7)."""
    return {
        "records": len(df),
        "columns": df.shape[1],
        "dtypes": df.dtypes.astype(str).rename("dtype").to_frame(),
        "missing": df.isna().sum().rename("missing_values").to_frame(),
    }


def chronological_split(df: pd.DataFrame, train_frac: float = 0.8):
    """Earlier 80 % of rows -> train, later 20 % -> test (df must be time-sorted)."""
    cut = int(len(df) * train_frac)
    return df.iloc[:cut].copy(), df.iloc[cut:].copy()


def get_xy(df: pd.DataFrame):
    return df[FEATURES], df[TARGET]


def build_input_row(season, month, hour, weekday, holiday, weathersit,
                    temp_c, humidity_pct, wind_kmh) -> pd.DataFrame:
    """Turn user-friendly form values into the exact row the models were trained on.

    * temperature / humidity / wind are converted to the dataset's normalised scale
    * ``workingday`` is derived: not a weekend and not a holiday
    """
    workingday = int(weekday not in (0, 6) and not holiday)
    row = {
        "season": int(season), "mnth": int(month), "hr": int(hour),
        "weekday": int(weekday), "weathersit": int(weathersit),
        "holiday": int(bool(holiday)), "workingday": workingday,
        "temp": float(temp_c) / TEMP_MAX_C,
        "hum": float(humidity_pct) / HUM_MAX,
        "windspeed": float(wind_kmh) / WIND_MAX_KMH,
    }
    return pd.DataFrame([row], columns=FEATURES)
