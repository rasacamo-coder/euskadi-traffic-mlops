"""View 1: Live Traffic Incidences across Euskadi (KPIs, Map & Official vs Predicted)."""

from __future__ import annotations

from typing import Any

import plotly.express as px
import streamlit as st

from traffic_mlops.frontend.api_client import fetch_and_score_live_incidences
from traffic_mlops.frontend.styles import (
    SEVERITY_COLORS,
    apply_clean_plotly_layout,
    kpi_card_html,
)

ROUTINE_TYPES = {"Puertos de montaña", "Vialidad invernal tramos"}


def render_live_traffic(model_info: dict[str, Any]) -> None:
    """Render live Open Data Euskadi map, distribution charts, and comparison table."""
    df, err = fetch_and_score_live_incidences(max_pages=4)
    if err:
        st.error(err)
        return
    if df.empty:
        st.info("Open Data Euskadi no devolvió incidencias activas en este instante.")
        return

    # Compact filter bar
    f1, f2, f3, f4 = st.columns([1.4, 1.6, 1.5, 0.8])
    provs = ["Todas"] + sorted(df["Provincia"].dropna().unique().tolist())
    sel_prov = f1.selectbox("Provincia", provs)
    types = ["Todos"] + sorted(df["Tipo"].dropna().unique().tolist())
    sel_type = f2.selectbox("Tipo de incidencia", types)
    exclude_routine = f3.checkbox("Excluir puertos y vialidad invernal", value=True)
    if f4.button("Actualizar", width="stretch"):
        fetch_and_score_live_incidences.clear()
        st.rerun()

    filtered = df.copy()
    if exclude_routine:
        filtered = filtered[~filtered["Tipo"].isin(ROUTINE_TYPES)]
    if sel_prov != "Todas":
        filtered = filtered[filtered["Provincia"] == sel_prov]
    if sel_type != "Todos":
        filtered = filtered[filtered["Tipo"] == sel_type]
    filtered = filtered.reset_index(drop=True)

    # Top KPI strip
    total_n = len(filtered)
    med_alta = int(filtered["Prediccion"].isin(["MEDIA", "ALTA"]).sum()) if total_n else 0
    labeled = filtered[filtered["Oficial"].notna()]
    acc_txt = (
        f"{float((labeled['Estado'] == 'Coincide').mean()) * 100:.1f}%"
        if not labeled.empty
        else "Sin etiquetas"
    )
    model_ver = model_info.get("model_version") or "-"
    cv_f1 = (model_info.get("metrics") or {}).get("cv_f1_macro_mean")
    model_note = f"CV F1 {cv_f1:.3f}" if isinstance(cv_f1, float) else "MLflow @champion"

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        kpi_card_html("Incidencias en carretera", str(total_n), "Fuente: Open Data Euskadi"),
        unsafe_allow_html=True,
    )
    k2.markdown(
        kpi_card_html(
            "Severidad media / alta",
            str(med_alta),
            f"{(med_alta / total_n * 100):.0f}% del total" if total_n else "0% del total",
        ),
        unsafe_allow_html=True,
    )
    k3.markdown(
        kpi_card_html(
            "Acierto frente a nivel oficial",
            acc_txt,
            f"{len(labeled)} incidencias etiquetadas",
        ),
        unsafe_allow_html=True,
    )
    k4.markdown(
        kpi_card_html("Modelo en produccion", f"v{model_ver}", model_note),
        unsafe_allow_html=True,
    )

    if filtered.empty:
        st.info("No hay incidencias que coincidan con los filtros seleccionados.")
        return

    # Main 65 / 35 layout: clean map + side summary charts
    col_map, col_side = st.columns([1.85, 1])
    with col_map:
        geo = filtered.dropna(subset=["lat", "lon"]).copy()
        if geo.empty:
            st.info("Ninguna de las incidencias filtradas incluye coordenadas GPS.")
        else:
            fig_map = px.scatter_map(
                geo,
                lat="lat",
                lon="lon",
                color="Prediccion",
                color_discrete_map=SEVERITY_COLORS,
                category_orders={"Prediccion": ["BAJA", "MEDIA", "ALTA"]},
                hover_name="Carretera",
                hover_data=[
                    "Provincia",
                    "Municipio",
                    "Tipo",
                    "Causa",
                    "Nivel oficial",
                    "Confianza (%)",
                ],
                zoom=8.1,
                center={"lat": 43.06, "lon": -2.62},
                map_style="carto-positron",
            )
            fig_map.update_traces(marker={"size": 12, "opacity": 0.9})
            apply_clean_plotly_layout(fig_map, height=430, legend_below=True)
            st.plotly_chart(fig_map, width="stretch")

    with col_side:
        sev_counts = (
            filtered["Prediccion"]
            .value_counts()
            .reindex(["BAJA", "MEDIA", "ALTA"], fill_value=0)
            .reset_index()
        )
        sev_counts.columns = ["Severidad", "Incidencias"]
        fig_sev = px.bar(
            sev_counts,
            x="Severidad",
            y="Incidencias",
            color="Severidad",
            color_discrete_map=SEVERITY_COLORS,
            title="Distribucion de severidad predicha",
        )
        apply_clean_plotly_layout(fig_sev, height=205, legend_below=False)
        fig_sev.update_layout(showlegend=False)
        st.plotly_chart(fig_sev, width="stretch")

        prov_counts = filtered["Provincia"].value_counts().reset_index()
        prov_counts.columns = ["Provincia", "Incidencias"]
        fig_prov = px.bar(
            prov_counts,
            x="Incidencias",
            y="Provincia",
            orientation="h",
            title="Incidencias por provincia",
        )
        fig_prov.update_traces(marker_color="#0f172a")
        apply_clean_plotly_layout(fig_prov, height=205, legend_below=False)
        st.plotly_chart(fig_prov, width="stretch")

    # Clean detail table & Official vs Predicted filter
    st.markdown("#### Listado en tiempo real y comparativa oficial vs predicho")
    only_labeled = st.checkbox("Mostrar solo incidencias con nivel oficial etiquetado", value=False)
    table_df = labeled if only_labeled else filtered
    cols = [
        "Fecha",
        "Provincia",
        "Carretera",
        "Municipio",
        "Tipo",
        "Causa",
        "Nivel oficial",
        "Prediccion",
        "Estado",
        "Confianza (%)",
    ]
    st.dataframe(table_df[cols], width="stretch", hide_index=True)
