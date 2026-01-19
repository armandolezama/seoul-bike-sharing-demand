from __future__ import annotations

import matplotlib.pyplot as plt
import streamlit as st


def render(daily_df):
    st.title("Demanda vs variables climáticas")
    st.markdown(
        "Curvas suavizadas de demanda diaria junto con temperatura, humedad y lluvia "
        "para observar cómo el clima modula los picos y valles de uso."
    )

    df_plot = daily_df.sort_values("day_of_year")
    fig, ax1 = plt.subplots(figsize=(10, 4))

    ax1.plot(df_plot["day_of_year"], df_plot["daily_rentals_smooth"], linewidth=2, label="Demanda (mm 7d)")
    ax1.set_xlabel("Día del año")
    ax1.set_ylabel("Rentas diarias")

    ax2 = ax1.twinx()

    if "temperature_c_smooth" in df_plot.columns:
        ax2.plot(df_plot["day_of_year"], df_plot["temperature_c_smooth"], linestyle="--", label="Temp (suav)")
    if "humidity_smooth" in df_plot.columns:
        ax2.plot(df_plot["day_of_year"], df_plot["humidity_smooth"], linestyle=":", label="Humedad (suav)")
    if "rainfall_mm_smooth" in df_plot.columns:
        ax2.plot(df_plot["day_of_year"], df_plot["rainfall_mm_smooth"], linestyle="-.", label="Lluvia (suav)")

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc="upper left")

    st.pyplot(fig)
