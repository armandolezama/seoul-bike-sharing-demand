from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import pandas as pd

from .config import AppConfig, default_config
from .features import add_time_features


# Streamlit is optional: this module must also work in notebooks/Colab.
try:
    import streamlit as st  # type: ignore

    cache_data = st.cache_data
except Exception:  # pragma: no cover

    def cache_data(*_args, **_kwargs):  # type: ignore
        def _decorator(fn):
            return fn

        return _decorator


@dataclass
class BikeData:
    bikes_df: pd.DataFrame
    daily_df: pd.DataFrame
    season_hour_pivot_mean: pd.DataFrame


RENAME_COLS: Dict[str, str] = {
    "Date": "date",
    "Rented Bike Count": "rented_bike_count",
    "Hour": "hour",
    "Temperature(°C)": "temperature_c",
    "Humidity(%)": "humidity",
    "Wind speed (m/s)": "wind_speed_ms",
    "Visibility (10m)": "visibility_10m",
    "Dew point temperature(°C)": "dew_point_temperature_c",
    "Solar Radiation (MJ/m2)": "solar_radiation_mjm2",
    "Rainfall(mm)": "rainfall_mm",
    "Snowfall (cm)": "snowfall_cm",
    "Seasons": "seasons",
    "Holiday": "holiday",
    "Functioning Day": "functioning_day",
}

WEATHER_COLS: List[str] = [
    "temperature_c",
    "humidity",
    "wind_speed_ms",
    "visibility_10m",
    "dew_point_temperature_c",
    "solar_radiation_mjm2",
    "rainfall_mm",
    "snowfall_cm",
]


@cache_data(show_spinner=False)
def load_raw_data(cfg: AppConfig | None = None) -> pd.DataFrame:
    """Load raw CSV.

    Important: the SeoulBike CSV includes the '°' symbol, so UTF-8 may fail.
    Default encoding is set in AppConfig (latin-1).
    """
    cfg = cfg or default_config()
    return pd.read_csv(cfg.data_path, encoding=cfg.encoding)


def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename = {k: v for k, v in RENAME_COLS.items() if k in df.columns}
    return df.rename(columns=rename)


@cache_data(show_spinner=False)
def clean_and_engineer(df_raw: pd.DataFrame) -> BikeData:
    """Clean + feature engineering shared by Streamlit and notebooks."""
    df = _standardize_columns(df_raw.copy())

    # typing
    df["date"] = pd.to_datetime(df["date"], dayfirst=True)
    df["hour"] = df["hour"].astype(int)

    # categories
    for col in ["seasons", "holiday", "functioning_day"]:
        if col in df.columns:
            df[col] = df[col].astype("category")

    # Add time features at hourly level (used for modeling + analysis)
    df = add_time_features(df)

    # Daily aggregation
    agg_dict = {
        "daily_rentals": ("rented_bike_count", "sum"),
        "seasons": ("seasons", "first"),
    }
    for col in WEATHER_COLS:
        if col in df.columns:
            agg_dict[col] = (col, "mean")

    daily_df = df.groupby("date", as_index=False).agg(**agg_dict).sort_values("date")

    # Daily calendar features (use hour placeholder to reuse the helper)
    daily_df = add_time_features(daily_df.assign(hour=12))
    daily_df.drop(columns=["hour", "datetime", "hour_sin", "hour_cos"], errors="ignore", inplace=True)

    # holiday at daily level
    if "holiday" in df.columns:
        holiday_daily = (
            df.groupby("date")["holiday"]
            .apply(lambda s: (s == "Holiday").any())
            .rename("is_holiday")
            .reset_index()
        )
        daily_df = daily_df.merge(holiday_daily, on="date", how="left")
    else:
        daily_df["is_holiday"] = False

    # functioning day at daily level
    if "functioning_day" in df.columns:
        func_daily = (
            df.groupby("date")["functioning_day"]
            .apply(lambda s: (s == "Yes").all())
            .rename("is_functioning_day")
            .reset_index()
        )
        daily_df = daily_df.merge(func_daily, on="date", how="left")
    else:
        daily_df["is_functioning_day"] = True

    # smoothing for exploratory curves
    window = 7
    daily_df["daily_rentals_smooth"] = daily_df["daily_rentals"].rolling(
        window=window, center=True, min_periods=1
    ).mean()

    for col in [c for c in ["temperature_c", "humidity", "rainfall_mm"] if c in daily_df.columns]:
        daily_df[f"{col}_smooth"] = daily_df[col].rolling(window=window, center=True, min_periods=1).mean()

    # season x hour pivot
    season_hour_summary = (
        df.groupby(["seasons", "hour"])["rented_bike_count"]
        .agg(["count", "mean", "median", "min", "max"])
        .reset_index()
    )
    season_hour_pivot_mean = season_hour_summary.pivot(index="hour", columns="seasons", values="mean")

    return BikeData(bikes_df=df, daily_df=daily_df, season_hour_pivot_mean=season_hour_pivot_mean)


@cache_data(show_spinner=False)
def get_data(cfg: AppConfig | None = None) -> BikeData:
    raw = load_raw_data(cfg)
    return clean_and_engineer(raw)
