"""View 1: Live Traffic Map, Probability Breakdown & On-Demand YOLO Camera Inspector."""

from __future__ import annotations

import base64
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from traffic_mlops.frontend.api_client import (
    fetch_and_score_live_incidences,
    fetch_nearest_camera_analysis,
)
from traffic_mlops.frontend.styles import (
    SEVERITY_COLORS,
    apply_clean_plotly_layout,
    kpi_card_html,
    severity_badge_html,
)

ROUTINE_TYPES = {"Puertos de montaña", "Vialidad invernal tramos"}
FOCUS_OPTIONS = [
    "Todas",
    "Solo avisos nuevos (sin nivel oficial)",
    "Solo MEDIA y ALTA",
    "Solo etiquetadas",
]


def _extract_selected_inc_key(event: Any) -> str | None:
    if event is None:
        return None
    sel = event.get("selection") if isinstance(event, dict) else getattr(event, "selection", None)
    if not sel:
        return None
    points = sel.get("points") if isinstance(sel, dict) else getattr(sel, "points", None)
    if not points:
        return None
    first = points[0]
    custom = (
        first.get("customdata") if isinstance(first, dict) else getattr(first, "customdata", None)
    )
    if isinstance(custom, (list, tuple)) and custom:
        return str(custom[0])
    if custom is not None:
        return str(custom)
    return None


def _clarity_cue(confidence_pct: float) -> str:
    if confidence_pct >= 75.0:
        return "Alta certeza"
    if confidence_pct >= 55.0:
        return "Caso intermedio"
    return "Caso ambiguo"


def _pick_default_inc_key(geo: pd.DataFrame) -> str:
    biz_priority = geo[
        (geo["Provincia"] == "BIZKAIA") & (geo["Prediccion"].isin(["MEDIA", "ALTA"]))
    ]
    if not biz_priority.empty:
        return str(biz_priority.iloc[0]["inc_key"])
    biz = geo[geo["Provincia"] == "BIZKAIA"]
    if not biz.empty:
        return str(biz.iloc[0]["inc_key"])
    return str(geo.iloc[0]["inc_key"])


def _render_visual_inspector(row: pd.Series) -> None:
    lat = row.get("lat")
    lon = row.get("lon")
    if lat is None or lon is None or pd.isna(lat) or pd.isna(lon):
        st.info("Esta incidencia no incluye coordenadas GPS para buscar camara cercana.")
        return

    st.markdown("##### Verificacion visual (API YOLO bajo demanda)")
    c_rad, c_btn = st.columns([1.4, 1])
    radius_km = c_rad.selectbox(
        "Radio de camara",
        [2.0, 3.0, 5.0, 10.0],
        index=1,
        format_func=lambda v: f"{v:.0f} km",
    )
    if c_btn.button("Refrescar foto", width="stretch"):
        fetch_nearest_camera_analysis.clear()

    with st.spinner("Consultando camara cercana y detecciones YOLO..."):
        ok_cam, cam_data = fetch_nearest_camera_analysis(
            float(lat), float(lon), max_km=float(radius_km)
        )

    if not ok_cam or not isinstance(cam_data, dict):
        st.warning("Servicio de vision YOLO (:8001) no disponible en este instante.")
        return

    if not cam_data.get("found"):
        reason = cam_data.get("reason") or (
            f"Sin camara publica con imagen activa a menos de {radius_km:.0f} km "
            "de esta incidencia."
        )
        st.info(reason)
        return

    labels = cam_data.get("labels") or {}
    yolo = cam_data.get("yolo") or {}
    cam_name = cam_data.get("camera_name") or cam_data.get("camera_id")
    dist_km = cam_data.get("distance_km")

    st.markdown(
        f"""
        <div class="section-card" style="padding:0.75rem 0.9rem;margin-bottom:0.55rem;">
          <div style="font-weight:700;color:#0f172a;font-size:0.9rem;">{cam_name}</div>
          <div style="color:#475569;font-size:0.8rem;margin-top:0.15rem;">
            {cam_data.get("road", "-")} · {cam_data.get("province", "-")} ·
            a <strong>{dist_km} km</strong> de la incidencia
          </div>
          <div style="color:#0f172a;font-size:0.82rem;margin-top:0.35rem;">
            Trafico visual: <strong>{labels.get("trafico", "-")}</strong>
            &nbsp;|&nbsp; Luz: {labels.get("luz", "-")}
            &nbsp;|&nbsp; Visibilidad: {labels.get("visibilidad", "-")}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Vehiculos", int(yolo.get("vehicle_count") or 0))
    m2.metric("Coches", int(yolo.get("cars") or 0))
    m3.metric("Pesados", int(yolo.get("heavy_vehicles") or 0))

    view_mode = st.radio(
        "Vista de camara",
        ["Con detecciones YOLO", "Foto original"],
        horizontal=True,
        label_visibility="collapsed",
    )
    img_b64 = (
        cam_data.get("annotated_image_b64")
        if view_mode == "Con detecciones YOLO"
        else cam_data.get("original_image_b64")
    )
    if img_b64:
        st.image(base64.b64decode(img_b64), width="stretch")


def render_live_traffic(model_info: dict[str, Any]) -> None:
    """Render live Open Data Euskadi map, interactive inspector, and comparison table."""
    df, err = fetch_and_score_live_incidences(max_pages=4)
    if err:
        st.error(err)
        return
    if df.empty:
        st.info("Open Data Euskadi no devolvio incidencias activas en este instante.")
        return

    # Compact filter bar
    f1, f2, f3, f4 = st.columns([1.2, 1.8, 1.5, 0.8])
    provs = ["Todas"] + sorted(df["Provincia"].dropna().unique().tolist())
    sel_prov = f1.selectbox("Provincia", provs)
    sel_focus = f2.selectbox("Foco", FOCUS_OPTIONS)
    has_non_routine = bool((~df["Tipo"].isin(ROUTINE_TYPES)).any())
    exclude_routine = f3.checkbox("Excluir puertos y vialidad invernal", value=has_non_routine)
    if f4.button("Actualizar", width="stretch"):
        fetch_and_score_live_incidences.clear()
        fetch_nearest_camera_analysis.clear()
        st.rerun()

    filtered = df.copy()
    if exclude_routine:
        filtered = filtered[~filtered["Tipo"].isin(ROUTINE_TYPES)]
    if sel_prov != "Todas":
        filtered = filtered[filtered["Provincia"] == sel_prov]
    if sel_focus == "Solo avisos nuevos (sin nivel oficial)":
        filtered = filtered[filtered["Oficial"].isna()]
    elif sel_focus == "Solo MEDIA y ALTA":
        filtered = filtered[filtered["Prediccion"].isin(["MEDIA", "ALTA"])]
    elif sel_focus == "Solo etiquetadas":
        filtered = filtered[filtered["Oficial"].notna()]
    filtered = filtered.reset_index(drop=True)

    # Top KPI strip
    total_n = len(filtered)
    unlabeled_n = int(filtered["Oficial"].isna().sum()) if total_n else 0
    med_alta = int(filtered["Prediccion"].isin(["MEDIA", "ALTA"]).sum()) if total_n else 0
    labeled = filtered[filtered["Oficial"].notna()]
    acc_txt = (
        f"{float((labeled['Estado'] == 'Coincide').mean()) * 100:.1f}%"
        if not labeled.empty
        else "Sin etiquetas"
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        kpi_card_html("Incidencias visibles", str(total_n), "Predichas en lote por FastAPI"),
        unsafe_allow_html=True,
    )
    k2.markdown(
        kpi_card_html(
            "Avisos nuevos sin nivel oficial",
            str(unlabeled_n),
            f"{(unlabeled_n / total_n * 100):.0f}% del filtro actual" if total_n else "0%",
        ),
        unsafe_allow_html=True,
    )
    k3.markdown(
        kpi_card_html(
            "Severidad media / alta",
            str(med_alta),
            f"{(med_alta / total_n * 100):.0f}% del filtro actual" if total_n else "0%",
        ),
        unsafe_allow_html=True,
    )
    k4.markdown(
        kpi_card_html(
            "Acierto en etiquetadas",
            acc_txt,
            f"{len(labeled)} incidencias con nivel oficial",
        ),
        unsafe_allow_html=True,
    )

    if filtered.empty:
        st.info("No hay incidencias que coincidan con los filtros seleccionados.")
        return

    geo = filtered.dropna(subset=["lat", "lon"]).reset_index(drop=True)

    # Main interactive workspace: clean map + right inspector
    col_map, col_inspector = st.columns([1.35, 1])
    with col_map:
        st.markdown("#### Mapa de incidencias en tiempo real")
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
                custom_data=["inc_key"],
                hover_name="Carretera",
                hover_data=[
                    "Provincia",
                    "Municipio",
                    "Tipo",
                    "Causa",
                    "Nivel oficial",
                    "Confianza (%)",
                ],
                zoom=8.05,
                center={"lat": 43.06, "lon": -2.62},
                map_style="carto-positron",
            )
            fig_map.update_traces(marker={"size": 12, "opacity": 0.9})
            apply_clean_plotly_layout(fig_map, height=470, legend_below=True)
            event = st.plotly_chart(
                fig_map,
                key="live_inc_map",
                on_select="rerun",
                selection_mode="points",
                width="stretch",
            )
            st.caption(
                "Haz clic en cualquier punto del mapa (o seleccionalo a la derecha) "
                "para ver sus probabilidades y buscar la camara mas cercana."
            )

            clicked_key = _extract_selected_inc_key(event)
            valid_keys = set(geo["inc_key"].tolist())
            if (
                clicked_key
                and clicked_key in valid_keys
                and clicked_key != st.session_state.get("last_map_click")
            ):
                st.session_state["last_map_click"] = clicked_key
                st.session_state["inc_selector"] = clicked_key

    with col_inspector:
        st.markdown("#### Inspector de incidencia y verificacion visual")
        inspect_df = geo if not geo.empty else filtered
        keys_list = inspect_df["inc_key"].tolist()
        if st.session_state.get("inc_selector") not in keys_list:
            st.session_state["inc_selector"] = _pick_default_inc_key(inspect_df)

        labels_by_key = {
            str(r["inc_key"]): (
                f"{r['Carretera']} ({r['Provincia']}) · {r['Tipo']} "
                f"— {r['Prediccion']} {r['Confianza (%)']:.0f}%"
            )
            for _, r in inspect_df.iterrows()
        }
        selected_key = st.selectbox(
            "Incidencia seleccionada",
            options=keys_list,
            key="inc_selector",
            format_func=lambda k: labels_by_key.get(k, k),
        )
        sel_row = inspect_df[inspect_df["inc_key"] == selected_key].iloc[0]

        conf_pct = float(sel_row["Confianza (%)"])
        clue = _clarity_cue(conf_pct)
        pred_sev = str(sel_row["Prediccion"])

        st.markdown(
            f"""
            <div class="section-card">
              <div style="display:flex;justify-content:space-between;align-items:center;
                          gap:0.5rem;flex-wrap:wrap;">
                <div>
                  <span style="font-size:1.05rem;font-weight:700;color:#0f172a;">
                    {sel_row["Carretera"]}
                  </span>
                  <span style="color:#64748b;font-size:0.84rem;">
                    · {sel_row["Provincia"]} · {sel_row["Municipio"]}
                  </span>
                </div>
                <div>{severity_badge_html(pred_sev)}</div>
              </div>
              <div style="color:#475569;font-size:0.82rem;margin-top:0.4rem;">
                <strong>{sel_row["Tipo"]}</strong> ({sel_row["Causa"]}) ·
                Sentido: {sel_row["Sentido"]} · Inicio: {sel_row["Fecha"] or "-"}<br>
                Nivel oficial: <strong>{sel_row["Nivel oficial"]}</strong> ·
                Confianza del modelo: <strong>{conf_pct:.1f}%</strong> ({clue})
              </div>
              <div class="prob-grid">
                <div class="prob-cell">
                  <div class="prob-cell-label">BAJA</div>
                  <div class="prob-cell-val">{float(sel_row["prob_baja"]):.1f}%</div>
                </div>
                <div class="prob-cell">
                  <div class="prob-cell-label">MEDIA</div>
                  <div class="prob-cell-val">{float(sel_row["prob_media"]):.1f}%</div>
                </div>
                <div class="prob-cell">
                  <div class="prob-cell-label">ALTA</div>
                  <div class="prob-cell-val">{float(sel_row["prob_alta"]):.1f}%</div>
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        _render_visual_inspector(sel_row)

    # Compact summary charts
    st.markdown("---")
    c_sev, c_prov = st.columns(2)
    with c_sev:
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
        apply_clean_plotly_layout(fig_sev, height=230, legend_below=False)
        fig_sev.update_layout(showlegend=False)
        st.plotly_chart(fig_sev, width="stretch")

    with c_prov:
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
        apply_clean_plotly_layout(fig_prov, height=230, legend_below=False)
        st.plotly_chart(fig_prov, width="stretch")

    # Full live table
    st.markdown("#### Listado en tiempo real y comparativa oficial vs predicho")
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
    st.dataframe(filtered[cols], width="stretch", hide_index=True)
