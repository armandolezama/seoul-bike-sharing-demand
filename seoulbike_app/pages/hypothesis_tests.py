from __future__ import annotations

import streamlit as st

from ..stats import anova_oneway, kruskal_oneway, two_group_test


def render(daily_df):
    st.title("Pruebas de hipótesis (interactivo)")

    st.markdown(
        "Esta página replica y extiende el enfoque del notebook: compara demanda entre grupos "
        "(por ejemplo estación, fin de semana, festivos) y reporta p-value + tamaño de efecto."
    )

    target = st.selectbox("Variable objetivo", ["daily_rentals"], index=0)

    group_options = {
        "Estación (seasons)": "seasons",
        "Fin de semana (is_weekend)": "is_weekend",
        "Festivo (is_holiday)": "is_holiday",
    }
    group_label = st.selectbox("Agrupar por", list(group_options.keys()), index=0)
    group_col = group_options[group_label]

    st.subheader("Prueba global")
    if group_col in ["seasons"]:
        res_a = anova_oneway(daily_df, group_col, target)
        res_k = kruskal_oneway(daily_df, group_col, target)
        st.write(res_a)
        st.write(res_k)
        st.caption("Tip: ANOVA asume normalidad/residuos; Kruskal es no paramétrica.")
    else:
        values = sorted(daily_df[group_col].dropna().unique().tolist())
        if len(values) != 2:
            st.warning(f"Se esperaban 2 grupos para {group_col}, pero hay: {values}")
            return
        a, b = values
        res_t = two_group_test(daily_df, group_col, target, a, b, method="t-test")
        res_m = two_group_test(daily_df, group_col, target, a, b, method="mannwhitney")
        st.write(res_t)
        st.write(res_m)

    st.subheader("Lectura recomendada")
    st.markdown(
        "- **p-value** te dice si hay evidencia estadística de diferencia (no el tamaño).\n"
        "- **tamaño de efecto** (eta², Cohen's d) te dice si la diferencia es pequeña o relevante.\n"
        "- En datasets grandes, es común obtener p-values pequeños con efectos pequeños: por eso el tamaño de efecto es clave."
    )
