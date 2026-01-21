from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def fig_year_curve_by_season(daily_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 4))
    df_plot = daily_df.sort_values("day_of_year")

    ax.plot(
        df_plot["day_of_year"],
        df_plot["daily_rentals_smooth"],
        label="Demanda diaria (media móvil 7 días)",
        linewidth=2,
    )

    # season shading (kept simple)
    if "seasons" in df_plot.columns:
        seasons = df_plot["seasons"].dropna().unique().tolist()
        used = set()
        for season in seasons:
            days = (
                df_plot.loc[df_plot["seasons"] == season, "day_of_year"]
                .dropna()
                .sort_values()
                .to_numpy()
            )
            if len(days) == 0:
                continue
            start = prev = int(days[0])
            for d in days[1:]:
                d = int(d)
                if d == prev + 1:
                    prev = d
                else:
                    ax.axvspan(start - 0.5, prev + 0.5, alpha=0.12, label=season if season not in used else None)
                    used.add(season)
                    start = prev = d
            ax.axvspan(start - 0.5, prev + 0.5, alpha=0.12, label=season if season not in used else None)

    ax.set_xlabel("Día del año")
    ax.set_ylabel("Demanda diaria (rentas)")
    ax.set_title("Evolución anual de la demanda diaria de bicicletas")
    ax.legend()
    return fig


def fig_heatmap_hour_season(season_hour_pivot_mean: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 5))
    cax = ax.imshow(season_hour_pivot_mean.values, aspect="auto", origin="lower")

    ax.set_xticks(range(len(season_hour_pivot_mean.columns)))
    ax.set_xticklabels(season_hour_pivot_mean.columns)
    ax.set_yticks(range(24))
    ax.set_yticklabels(season_hour_pivot_mean.index)
    ax.set_xlabel("Estación")
    ax.set_ylabel("Hora del día")
    fig.colorbar(cax, ax=ax, label="Demanda promedio (rentas)")
    return fig


def fig_hist_daily_rentals(daily_df: pd.DataFrame, season: str | None = None):
    df = daily_df if not season or season == "Todas" else daily_df[daily_df["seasons"] == season]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.hist(df["daily_rentals"], bins=20, edgecolor="black")
    ax.set_xlabel("Rentas diarias")
    ax.set_ylabel("Frecuencia")
    ax.set_title(f"Distribución de rentas ({season or 'Todas'})")
    return fig


def fig_scatter_temp_vs_rentals(daily_df: pd.DataFrame, season: str | None = None):
    df = daily_df if not season or season == "Todas" else daily_df[daily_df["seasons"] == season]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(df["temperature_c"], df["daily_rentals"], alpha=0.4, s=15)
    ax.set_xlabel("Temperatura media diaria (°C)")
    ax.set_ylabel("Rentas diarias")
    ax.set_title(f"Demanda vs temperatura ({season or 'Todas'})")
    return fig


def fig_demand_vs_calendar(daily_df: pd.DataFrame):
    df = daily_df.copy()

    # 1) Asegura índice datetime
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
        df = df.set_index("Date")
    elif "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], dayfirst=True)
        df = df.set_index("date")
    else:
        df.index = pd.to_datetime(df.index)

    # 2) Asegura columna de demanda diaria
    # Ajusta el nombre si en tu df se llama distinto
    y_raw = df["daily_rentals"] if "daily_rentals" in df.columns else df["Rented Bike Count"]

    # 3) Weekend robusto: Mon=0..Sun=6
    weekday_arr = df.index.weekday

    is_weekend = (weekday_arr >= 5)

    # 4) Holiday robusto (si viene como bool o como string)
    if "is_holiday" in df.columns:
        is_holiday = df["is_holiday"].astype(bool).to_numpy()
    elif "Holiday" in df.columns:
        is_holiday = (df["Holiday"].astype(str) == "Holiday").to_numpy()
    else:
        is_holiday = np.zeros(len(df), dtype=bool)

    x = np.arange(len(df))
    y = y_raw.rolling(7, center=True, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(x, y, label="Rentas diarias (media móvil)")

    ymin, ymax = ax.get_ylim()

    # 5) Sombreado de fin de semana (más visible y sin 365 spans)
    ax.fill_between(
        x, ymin, ymax,
        where=is_weekend,
        step="pre",
        color="#1B5E20",
        alpha=0.15,   # súbelo a 0.2–0.25 si aún se ve tenue
        label="Fin de semana",
    )

    # 6) Festivos como líneas (con alpha moderado)
    holiday_x = x[is_holiday]

    added_label = False
    for xi in holiday_x:
        ax.axvline(xi, linestyle="--", alpha=0.35, label="Día festivo" if not added_label else None)
        added_label = True

    ax.set_title("Demanda diaria con fines de semana y festivos")
    ax.set_xlabel("Día del año")
    ax.set_ylabel("Demanda diaria (rentas)")
    ax.legend()

    return fig
