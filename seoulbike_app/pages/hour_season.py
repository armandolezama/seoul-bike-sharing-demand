from __future__ import annotations

import streamlit as st

from ..plots import fig_heatmap_hour_season


def render(season_hour_pivot_mean):
    st.title("Patrones por hora y estación")
    st.markdown("Mapa de calor: demanda promedio por hora del día en cada estación.")
    st.pyplot(fig_heatmap_hour_season(season_hour_pivot_mean))
