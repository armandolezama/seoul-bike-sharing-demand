from __future__ import annotations

import streamlit as st

from ..plots import fig_demand_vs_calendar


def render(daily_df):
    st.title("Demanda vs fines de semana y días festivos")
    st.markdown(
        "Curva suavizada de demanda diaria con la indicación de fines de semana "
        "y días festivos para observar el impacto del calendario."
    )
    st.pyplot(fig_demand_vs_calendar(daily_df))
