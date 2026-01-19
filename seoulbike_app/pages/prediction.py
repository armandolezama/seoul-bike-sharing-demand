from __future__ import annotations

import streamlit as st


def render():
    st.title("Predicción de demanda (siguiente etapa)")
    st.info(
        "Esta sección se habilita cuando entrenemos y guardemos un modelo en /models.\n\n"
        "Siguiente paso: crear un notebook + script de entrenamiento y luego cargarlo aquí."
    )
