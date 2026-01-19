from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import pandas as pd
import streamlit as st

from .config import AppConfig, default_config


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
    "solar_radiation_mjm2",
    "rainfall_mm",
    "snowfall_cm",
]


@st.cache_data(show_spinner=False)
def load_raw_data(cfg: AppConfig | None = None) -> pd.DataFrame:
    """Load raw CSV."""
    cfg = cfg or default_config()
    df = pd.read_csv(cfg.data_path, encoding=cfg.encoding)
    return df


def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename = {k: v for k, v in RENAME_COLS.items() if k in df.columns}
    return df.rename(columns=rename)


@st.cache_data(show_spinner=False)
def clean_and_engineer(df_raw: pd.DataFrame) -> BikeData:
    """Clean + feature engineering shared by Streamlit and notebooks."""
    df = _standardize_columns(df_raw.copy())

    # basic typing
    df["date"] = pd.to_datetime(df["date"], dayfirst=True)
    df["hour"] = df["hour"].astype(int)

    for col in ["seasons", "holiday", "functioning_day"]:
        if col in df.columns:
            df[col] = df[col].astype("category")

    # daily aggregation
    daily_df = (
        df.groupby("date", as_index=False)
        .agg(
            daily_rentals=("rented_bike_count", "sum"),
            seasons=("seasons", "first"),
            **{col: (col, "mean") for col in WEATHER_COLS if col in df.columns},
        )
        .sort_values("date")
    )

    daily_df["day_of_year"] = daily_df["date"].dt.dayofyear
    daily_df["weekday"] = daily_df["date"].dt.dayofweek
    daily_df["is_weekend"] = daily_df["weekday"] >= 5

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

    # smoothing for exploratory curves
    window = 7
    daily_df["daily_rentals_smooth"] = (
        daily_df["daily_rentals"].rolling(window=window, center=True, min_periods=1).mean()
    )

    for col in [c for c in ["temperature_c", "humidity", "rainfall_mm"] if c in daily_df.columns]:
        daily_df[f"{col}_smooth"] = (
            daily_df[col].rolling(window=window, center=True, min_periods=1).mean()
        )

    # season x hour pivot
    season_hour_summary = (
        df.groupby(["seasons", "hour"])["rented_bike_count"]
        .agg(["count", "mean", "median", "min", "max"])
        .reset_index()
    )
    season_hour_pivot_mean = season_hour_summary.pivot(index="hour", columns="seasons", values="mean")

    return BikeData(bikes_df=df, daily_df=daily_df, season_hour_pivot_mean=season_hour_pivot_mean)


@st.cache_data(show_spinner=False)
def get_data(cfg: AppConfig | None = None) -> BikeData:
    raw = load_raw_data(cfg)
    return clean_and_engineer(raw)
