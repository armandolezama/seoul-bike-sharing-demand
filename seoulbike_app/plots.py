from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd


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
    fig, ax = plt.subplots(figsize=(10, 4))
    df_plot = daily_df.sort_values("day_of_year")

    ax.plot(df_plot["day_of_year"], df_plot["daily_rentals_smooth"], linewidth=2, label="Rentas diarias (media móvil)")

    weekend_days = sorted(df_plot.loc[df_plot["is_weekend"], "day_of_year"].unique())
    ranges = []
    start = prev = None
    for d in weekend_days:
        if start is None:
            start = prev = d
        elif d == prev + 1:
            prev = d
        else:
            ranges.append((start, prev))
            start = prev = d
    if start is not None:
        ranges.append((start, prev))

    first = True
    for a, b in ranges:
        ax.axvspan(a - 0.5, b + 0.5, alpha=0.15, label="Fin de semana" if first else None)
        first = False

    if "is_holiday" in df_plot.columns:
        holiday_days = sorted(df_plot.loc[df_plot["is_holiday"], "day_of_year"].unique())
        first = True
        for d in holiday_days:
            ax.axvline(d, linestyle="--", alpha=0.6, linewidth=1, label="Día festivo" if first else None)
            first = False

    ax.set_xlabel("Día del año")
    ax.set_ylabel("Demanda diaria (rentas)")
    ax.set_title("Demanda diaria con fines de semana y festivos")

    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax.legend(unique.values(), unique.keys(), loc="upper left")
    return fig
