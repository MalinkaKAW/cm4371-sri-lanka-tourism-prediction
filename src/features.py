"""Feature engineering for monthly tourist arrivals in Sri Lanka.

Every lag feature uses only months BEFORE the month being predicted,
so nothing from the future leaks into the model.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "srilanka_tourist_arrivals_2014_2026_nov.csv"
TARGET = "Tourist_Arrivals"

# Periods when outside events, not seasonality, drove arrivals.
DISRUPTIONS = [
    ("2019-04-01", "2019-12-01"),  # Easter Sunday attacks and recovery
    ("2020-03-01", "2021-12-01"),  # COVID-19 border closure and slow reopening
    ("2022-04-01", "2022-12-01"),  # Economic crisis
]

# Below this, year-on-year ratios are meaningless (closure/reopening months).
MIN_ARRIVALS = 5000

FEATURES = [
    "year", "month", "month_sin", "month_cos",
    "lag_1", "lag_2", "lag_3", "lag_12", "rolling_mean_3",
    "yoy_change_1", "disruption",
]


def load_data(path=DATA_PATH):
    df = pd.read_csv(path, parse_dates=["Date"])
    return df.sort_values("Date").reset_index(drop=True)


def add_features(df):
    """Return a copy of df with the model features added."""
    out = df.copy()
    y = out[TARGET].astype(float)

    out["year"] = out["Date"].dt.year
    out["month"] = out["Date"].dt.month
    # Sine/cosine place December next to January.
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12)

    for k in (1, 2, 3, 12):
        out[f"lag_{k}"] = y.shift(k)
    out["rolling_mean_3"] = y.shift(1).rolling(3).mean()

    # Was last month above or below the same month a year earlier? (log ratio)
    out["yoy_change_1"] = np.log1p(y.shift(1)) - np.log1p(y.shift(13))

    out["disruption"] = 0
    for start, end in DISRUPTIONS:
        out.loc[out["Date"].between(start, end), "disruption"] = 1

    # True when year-on-year comparisons are meaningful for this row.
    recent = pd.concat([y, y.shift(1), y.shift(12), y.shift(13)], axis=1)
    out["usable"] = recent.min(axis=1, skipna=False) >= MIN_ARRIVALS
    return out


def make_dataset(df=None):
    """Load, add features, and drop the first 13 months (no lag history)."""
    data = add_features(load_data() if df is None else df)
    return data.dropna(subset=FEATURES).reset_index(drop=True)
