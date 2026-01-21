import streamlit as st

from seoulbike_app.data import get_data
from seoulbike_app.pages import (
    overview,
    hour_season,
    distribution,
    climate,
    calendar,
    hypothesis_tests,
    prediction,
)

st.set_page_config(page_title="Seoul Bike Sharing - DS", layout="wide")

# Load data once (cached)
data = get_data()

PAGES = {
    "Visión general": lambda: overview.render(data.daily_df),
    "Hora vs estación": lambda: hour_season.render(data.season_hour_pivot_mean),
    "Distribución": lambda: distribution.render(data.daily_df),
    "Clima": lambda: climate.render(data.daily_df),
    "Calendario": lambda: calendar.render(data.daily_df),
    "Pruebas de hipótesis": lambda: hypothesis_tests.render(data.daily_df),
    "Predicción (próximo)": prediction.render,
}

st.sidebar.title("Navegación")
page_name = st.sidebar.radio("Ir a:", list(PAGES.keys()))
PAGES[page_name]()
