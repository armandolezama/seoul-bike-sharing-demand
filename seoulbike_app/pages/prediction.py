from __future__ import annotations

from datetime import date as date_type

import pandas as pd
import streamlit as st

from ..model import load_pipeline


def render():
    st.title("Predicción de demanda")

    pipeline = load_pipeline()

    if pipeline is None:
        st.info(
            "Aún no hay un modelo entrenado.\n\n"
            "Ejecuta el notebook `notebooks/02_modeling.ipynb` y guarda el pipeline en `models/bike_demand_pipeline.joblib`."
        )
        return

    st.success("Modelo cargado ✅")

    with st.form("predict_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            d: date_type = st.date_input("Fecha", value=pd.Timestamp("2018-06-01").date())
            hour = st.slider("Hora", min_value=0, max_value=23, value=8)

        with col2:
            season = st.selectbox("Temporada", ["Spring", "Summer", "Autumn", "Winter"], index=2)
            holiday = st.selectbox("Holiday", ["Holiday", "No Holiday"], index=1)
            functioning = st.selectbox("Functioning Day", ["Yes", "No"], index=0)

        with col3:
            temperature_c = st.number_input("Temperature (°C)", value=20.0)
            humidity = st.number_input("Humidity (%)", value=50.0)
            wind_speed_ms = st.number_input("Wind speed (m/s)", value=2.0)
            visibility_10m = st.number_input("Visibility (10m)", value=1500.0)

        # extra weather in expander to avoid clutter
        with st.expander("Más variables climáticas"):
            dew_point_temperature_c = st.number_input("Dew point temperature (°C)", value=10.0)
            solar_radiation_mjm2 = st.number_input("Solar Radiation (MJ/m2)", value=0.6)
            rainfall_mm = st.number_input("Rainfall (mm)", value=0.0)
            snowfall_cm = st.number_input("Snowfall (cm)", value=0.0)

        submitted = st.form_submit_button("Predecir")

    if not submitted:
        return

    row = {
        "date": pd.to_datetime(d),
        "hour": int(hour),
        "temperature_c": float(temperature_c),
        "humidity": float(humidity),
        "wind_speed_ms": float(wind_speed_ms),
        "visibility_10m": float(visibility_10m),
        "dew_point_temperature_c": float(dew_point_temperature_c),
        "solar_radiation_mjm2": float(solar_radiation_mjm2),
        "rainfall_mm": float(rainfall_mm),
        "snowfall_cm": float(snowfall_cm),
        "seasons": season,
        "holiday": holiday,
        "functioning_day": functioning,
    }

    X = pd.DataFrame([row])

    try:
        pred = float(pipeline.predict(X)[0])
    except Exception as e:
        st.error("El modelo no pudo predecir con esos inputs.")
        st.exception(e)
        return

    st.metric("Demanda estimada (rented_bike_count)", f"{pred:,.0f}")
