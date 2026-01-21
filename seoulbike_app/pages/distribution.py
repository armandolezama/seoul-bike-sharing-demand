from __future__ import annotations

import streamlit as st

from ..plots import fig_hist_daily_rentals, fig_scatter_temp_vs_rentals


def render(daily_df):
    st.title("Distribución y relaciones básicas")
    st.markdown(
        "Explora la distribución de las rentas diarias y su relación con la temperatura, "
        "filtrando por estación del año."
    )

    seasons = ["Todas"] + sorted(daily_df["seasons"].unique().tolist())
    season_sel = st.selectbox("Estación", seasons, index=0)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Histograma de rentas diarias")
        st.pyplot(fig_hist_daily_rentals(daily_df, season_sel))

    with col2:
        st.subheader("Rentas vs temperatura media")
        st.pyplot(fig_scatter_temp_vs_rentals(daily_df, season_sel))
