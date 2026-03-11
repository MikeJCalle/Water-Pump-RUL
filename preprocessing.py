"""
preprocessing.py
Data loading, cleaning, RUL categorisation, and sensor selection.

Handles the real anseldsouza Kaggle dataset:
  https://www.kaggle.com/datasets/anseldsouza/water-pump-rul-predictive-maintenance

Key real-dataset quirks handled here:
  - sensor_15 is entirely NaN  → dropped automatically
  - Some sensors have up to ~10% NaN  → forward-fill then back-fill
  - rul column must exist; if missing, raises a clear error
  - timestamp column may be called 'timestamp' or unnamed index
"""

import numpy as np
import pandas as pd

# ── Category definitions ──────────────────────────────────────────────────────
CATEGORY_NAMES = {
    0: "Extremely Low RUL",
    1: "Moderately Low RUL",
    2: "Moderately High RUL",
    3: "Extremely High RUL",
}

# Sensors known to be all-NaN in the real dataset
_KNOWN_ALL_NAN = {"sensor_15"}


def load_data(path: str, n_rows: int = 10_000) -> pd.DataFrame:
    """
    Load the first `n_rows` rows from the Kaggle CSV.

    Cleaning steps (in order):
      1. Normalise column names to lower-case, stripped
      2. Drop columns that are entirely NaN (e.g. sensor_15 in real data)
      3. For sensor columns: forward-fill NaN, then back-fill any leading NaN
      4. Assert that 'rul' column is present
    Returns the cleaned DataFrame.
    """
    df = pd.read_csv(path, nrows=n_rows)

    # Normalise column names
    df.columns = [c.strip().lower() for c in df.columns]

    # Drop fully-NaN columns
    all_nan_cols = [c for c in df.columns if df[c].isna().all()]
    if all_nan_cols:
        print(f"  [load_data] Dropping all-NaN columns: {all_nan_cols}")
        df.drop(columns=all_nan_cols, inplace=True)

    # Verify RUL column exists
    if "rul" not in df.columns:
        raise ValueError(
            "The dataset must contain a 'rul' column. "
            "Please use the anseldsouza version of the dataset:\n"
            "  https://www.kaggle.com/datasets/anseldsouza/water-pump-rul-predictive-maintenance"
        )

    # Fill NaN in sensor columns only (forward then backward)
    sensor_cols = [c for c in df.columns if c.startswith("sensor_")]
    df[sensor_cols] = df[sensor_cols].ffill().bfill()

    # Confirm no remaining NaN in sensor columns
    remaining_nan = df[sensor_cols].isna().sum().sum()
    if remaining_nan:
        print(f"  [load_data] Warning: {remaining_nan} NaN values remain "
              f"after fill. They will be treated as 0.")
        df[sensor_cols] = df[sensor_cols].fillna(0.0)

    print(f"  [load_data] Loaded {len(df)} rows, {len(sensor_cols)} sensor columns.")
    return df


def assign_rul_categories(rul_series) -> tuple:
    """
    Convert continuous RUL into 4 ordinal health categories.

    Category mapping
    ----------------
    0 — Extremely Low RUL   : rul < Q10
    1 — Moderately Low RUL  : Q10 <= rul < Q50
    2 — Moderately High RUL : Q50 <= rul < Q90
    3 — Extremely High RUL  : rul >= Q90

    Returns
    -------
    categories : ndarray[int], shape (n,)
    quantiles  : dict  {Q10, Q50, Q90}
    """
    rul = np.asarray(rul_series, dtype=float)

    Q10 = float(np.percentile(rul, 10))
    Q50 = float(np.percentile(rul, 50))   # median
    Q90 = float(np.percentile(rul, 90))

    categories = np.zeros(len(rul), dtype=int)
    categories[rul < Q10] = 0
    categories[(rul >= Q10) & (rul < Q50)] = 1
    categories[(rul >= Q50) & (rul < Q90)] = 2
    categories[rul >= Q90] = 3

    return categories, {"Q10": Q10, "Q50": Q50, "Q90": Q90}


def get_sensor_columns(df: pd.DataFrame) -> list:
    """Return sorted list of all sensor_XX columns present in df."""
    return sorted([c for c in df.columns if c.startswith("sensor_")])


def select_sensors(df: pd.DataFrame, n: int = 10) -> list:
    """
    Systematically select n sensors from the available sensor columns.
    Uses uniform stride to ensure even coverage across sensor_00..sensor_51.
    Any all-NaN sensors are already dropped by load_data(), so selection
    always returns valid sensors.
    """
    all_sensors = get_sensor_columns(df)
    if len(all_sensors) <= n:
        return all_sensors
    step = len(all_sensors) // n
    return all_sensors[::step][:n]


def sensor_array(df: pd.DataFrame, sensor_name: str) -> np.ndarray:
    """Return a clean float64 numpy array for a sensor column."""
    arr = df[sensor_name].to_numpy(dtype=np.float64)
    # Paranoia check — should already be clean after load_data
    if np.isnan(arr).any():
        arr = pd.Series(arr).ffill().bfill().fillna(0.0).to_numpy()
    return arr
