from __future__ import annotations

import streamlit as st

from ..plots import fig_year_curve_by_season


def render(daily_df):
    st.title("Visión general de la demanda")

    st.markdown(
        "Esta sección resume la demanda anual del sistema de bicicletas compartidas, "
        "destacando estacionalidad y niveles generales de uso."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Renta diaria promedio", f"{daily_df['daily_rentals'].mean():.0f}")

    with col2:
        max_day = daily_df.loc[daily_df["daily_rentals"].idxmax()]
        st.metric(
            "Día de máxima demanda",
            max_day["date"].strftime("%Y-%m-%d"),
            f"{int(max_day['daily_rentals'])} rentas",
        )

    with col3:
        season_mean = daily_df.groupby("seasons")["daily_rentals"].mean().sort_values(ascending=False)
        top_season = season_mean.index[0]
        st.metric("Estación con mayor demanda", str(top_season), f"{season_mean.iloc[0]:.0f} rentas/día")

    st.subheader("Curva anual de demanda por estaciones")
    st.pyplot(fig_year_curve_by_season(daily_df))
