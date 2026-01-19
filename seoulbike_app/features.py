from __future__ import annotations

import numpy as np
import pandas as pd


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar + cyclical time features.

    Expects at least:
      - date (datetime-like)
      - hour (0-23)

    Returns a copy with extra columns:
      - datetime
      - day_of_year, day_of_week, month, is_weekend
      - hour_sin, hour_cos
      - doy_sin, doy_cos
    """
    out = df.copy()

    # Robust typing
    if "date" in out.columns and not np.issubdtype(out["date"].dtype, np.datetime64):
        out["date"] = pd.to_datetime(out["date"], dayfirst=True, errors="coerce")

    if "hour" in out.columns:
        out["hour"] = out["hour"].astype(int)

    if "date" in out.columns and "hour" in out.columns:
        out["datetime"] = out["date"] + pd.to_timedelta(out["hour"], unit="h")

    if "date" in out.columns:
        out["day_of_year"] = out["date"].dt.dayofyear
        out["day_of_week"] = out["date"].dt.dayofweek
        out["month"] = out["date"].dt.month
        out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)

        # Cyclical day-of-year
        doy = out["day_of_year"].astype(float)
        out["doy_sin"] = np.sin(2 * np.pi * doy / 365.0)
        out["doy_cos"] = np.cos(2 * np.pi * doy / 365.0)

    if "hour" in out.columns:
        hr = out["hour"].astype(float)
        out["hour_sin"] = np.sin(2 * np.pi * hr / 24.0)
        out["hour_cos"] = np.cos(2 * np.pi * hr / 24.0)

    return out
