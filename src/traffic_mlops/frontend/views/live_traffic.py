"""View 1: Live Traffic Map with layered camera pins, halo markers, XAI factors & YOLOv8n."""

from __future__ import annotations

import base64
import html
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from traffic_mlops.features.preprocessing import UNPLANNED_INCIDENCE_TYPES
from traffic_mlops.frontend.api_client import (
    download_s3_image_bytes,
    fetch_active_cameras,
    fetch_and_score_live_incidences,
    fetch_camera_analysis_by_id,
    fetch_incidence_explanation,
    fetch_live_datex2_records,
    fetch_nearest_camera_analysis,
    get_osm_road_index,
    load_incidence_snapshot,
    load_recent_snapshots,
)
from traffic_mlops.frontend.styles import (
    SEVERITY_COLORS,
    apply_clean_plotly_layout,
    explanation_chips_html,
    kpi_card_html,
    probability_bars_html,
    severity_badge_html,
)
from traffic_mlops.ingestion.datex2_client import (
    format_datex2_summary_es,
    match_datex2_to_incidence,
)
from traffic_mlops.ingestion.osm_loader import format_osm_summary_es

ROUTINE_TYPES = {"Puertos de montaña", "Vialidad invernal tramos"}
SCOPE_OPTIONS = [
    "Imprevistos (Accidente / Seguridad / Clima)",
    "Incluir obras planificadas",
    "Todo (incluye puertos y vialidad invernal)",
]
FOCUS_OPTIONS = [
    "Todas",
    "Solo avisos nuevos (sin nivel oficial)",
    "Solo MEDIA y ALTA",
    "Solo etiquetadas",
]


def _extract_clicked_token(event: Any) -> str | None:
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
    road_non_routine = geo[~geo["Tipo"].isin(ROUTINE_TYPES)]
    pool = road_non_routine if not road_non_routine.empty else geo
    med_alta = pool[pool["Prediccion"].isin(["MEDIA", "ALTA"])]
    if not med_alta.empty:
        return str(med_alta.iloc[0]["inc_key"])
    return str(pool.iloc[0]["inc_key"])


def _format_madrid_ts(raw_ts: Any) -> str:
    if raw_ts is None:
        return "-"
    ts = pd.to_datetime(raw_ts, errors="coerce", utc=True)
    if pd.isna(ts):
        return str(raw_ts)[:16].replace("T", " ")
    return ts.tz_convert("Europe/Madrid").strftime("%Y-%m-%d %H:%M")


def _render_snapshot_panel(snapshot: dict[str, Any]) -> None:
    cam_name = snapshot.get("camera_name") or snapshot.get("camera_id") or "Cámara CCTV"
    dist_km = snapshot.get("distance_km")
    ts_txt = _format_madrid_ts(snapshot.get("captured_at"))

    st.markdown(
        f"""
        <div class="section-card" style="padding:0.75rem 0.95rem;margin-bottom:0.55rem;">
          <div style="font-weight:700;color:#0f172a;font-size:0.9rem;">{cam_name}</div>
          <div style="color:#475569;font-size:0.8rem;margin-top:0.15rem;">
            {snapshot.get("road", "-")} · {snapshot.get("province", "-")} ·
            a <strong>{dist_km} km</strong> ·
            Captura inicial t0: <strong>{ts_txt} (hora local)</strong>
          </div>
          <div style="color:#0f172a;font-size:0.82rem;margin-top:0.35rem;">
            Tráfico visual: <strong>{snapshot.get("traffic_label") or "-"}</strong>
            &nbsp;|&nbsp; Luz: {snapshot.get("light_label") or "-"}
            &nbsp;|&nbsp; Visibilidad: {snapshot.get("visibility_label") or "-"}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Vehículos (t0)", int(snapshot.get("vehicle_count") or 0))
    m2.metric("Coches (t0)", int(snapshot.get("cars") or 0))
    m3.metric("Pesados (t0)", int(snapshot.get("heavy_vehicles") or 0))

    orig_bytes = download_s3_image_bytes(snapshot.get("original_s3_uri"))
    yolo_bytes = download_s3_image_bytes(snapshot.get("annotated_s3_uri"))
    if orig_bytes or yolo_bytes:
        col_orig, col_yolo = st.columns(2)
        with col_orig:
            if orig_bytes:
                st.caption("Captura original (t0)")
                st.image(orig_bytes, width="stretch")
        with col_yolo:
            if yolo_bytes:
                st.caption("Detecciones YOLOv8n (t0)")
                st.image(yolo_bytes, width="stretch")


def _render_live_camera_panel(row: pd.Series, override_cam_id: str | None) -> None:
    c_rad, c_btn = st.columns([1.4, 1])
    radius_km = c_rad.selectbox(
        "Radio de búsqueda CCTV",
        [2.0, 3.0, 5.0, 10.0],
        index=1,
        format_func=lambda v: f"{v:.0f} km",
    )
    if c_btn.button("Refrescar foto", width="stretch"):
        fetch_nearest_camera_analysis.clear()
        fetch_camera_analysis_by_id.clear()
        load_incidence_snapshot.clear()

    if override_cam_id:
        c_back, _ = st.columns([1.6, 1])
        if c_back.button("Volver a cámara cercana de la incidencia", width="stretch"):
            st.session_state["selected_cam_override"] = None
            st.rerun()

        with st.spinner(f"Analizando cámara {override_cam_id} con YOLOv8n..."):
            ok_cam, cam_data = fetch_camera_analysis_by_id(str(override_cam_id))
    else:
        lat = row.get("lat")
        lon = row.get("lon")
        if lat is None or lon is None or pd.isna(lat) or pd.isna(lon):
            st.info(
                "Esta incidencia no incluye coordenadas GPS. "
                "Puedes clicar cualquier punto de cámara en el mapa para verla en directo."
            )
            return
        with st.spinner("Consultando cámara cercana y detecciones YOLOv8n..."):
            ok_cam, cam_data = fetch_nearest_camera_analysis(
                float(lat), float(lon), max_km=float(radius_km)
            )

    if not ok_cam or not isinstance(cam_data, dict):
        st.warning("Servicio de visión YOLO (:8001) no disponible en este instante.")
        return

    if not cam_data.get("found"):
        reason = cam_data.get("reason") or (
            f"Sin cámara pública con imagen activa a menos de {radius_km:.0f} km."
        )
        st.info(reason)
        return

    labels = cam_data.get("labels") or {}
    yolo = cam_data.get("yolo") or {}
    cam_name = cam_data.get("camera_name") or cam_data.get("camera_id")
    dist_km = cam_data.get("distance_km")
    dist_txt = (
        "Selección directa en el mapa"
        if override_cam_id
        else f"a <strong>{dist_km} km</strong> de la incidencia"
    )

    st.markdown(
        f"""
        <div class="section-card" style="padding:0.75rem 0.95rem;margin-bottom:0.55rem;">
          <div style="font-weight:700;color:#0f172a;font-size:0.9rem;">{cam_name}</div>
          <div style="color:#475569;font-size:0.8rem;margin-top:0.15rem;">
            {cam_data.get("road", "-")} · {cam_data.get("province", "-")} · {dist_txt}
          </div>
          <div style="color:#0f172a;font-size:0.82rem;margin-top:0.35rem;">
            Tráfico visual: <strong>{labels.get("trafico", "-")}</strong>
            &nbsp;|&nbsp; Luz: {labels.get("luz", "-")}
            &nbsp;|&nbsp; Visibilidad: {labels.get("visibilidad", "-")}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Vehículos", int(yolo.get("vehicle_count") or 0))
    m2.metric("Coches", int(yolo.get("cars") or 0))
    m3.metric("Pesados", int(yolo.get("heavy_vehicles") or 0))

    orig_b64 = cam_data.get("original_image_b64")
    yolo_b64 = cam_data.get("annotated_image_b64")
    if orig_b64 or yolo_b64:
        col_orig, col_yolo = st.columns(2)
        with col_orig:
            if orig_b64:
                st.caption("Captura original CCTV")
                st.image(base64.b64decode(orig_b64), width="stretch")
        with col_yolo:
            if yolo_b64:
                roi_txt = " (con enfoque ROI)" if yolo.get("roi_assisted") else ""
                st.caption(f"Detecciones YOLOv8n{roi_txt}")
                st.image(base64.b64decode(yolo_b64), width="stretch")


def _render_visual_inspector(row: pd.Series) -> None:
    st.markdown("##### Verificación visual (API YOLO)")
    override_cam_id = st.session_state.get("selected_cam_override")

    if override_cam_id:
        _render_live_camera_panel(row, override_cam_id)
        return

    inc_id = str(row.get("incidence_id") or "")
    snapshot = load_incidence_snapshot(inc_id)
    if snapshot:
        tab_t0, tab_live = st.tabs(["Captura inicial (t0)", "Cámara en directo"])
        with tab_t0:
            _render_snapshot_panel(snapshot)
        with tab_live:
            _render_live_camera_panel(row, None)
    else:
        _render_live_camera_panel(row, None)
        if inc_id:
            st.caption("Sin captura inicial t0 archivada en MinIO aún para esta incidencia.")


def _build_map_figure(
    geo: pd.DataFrame,
    cams_df: pd.DataFrame,
    show_cameras: bool,
    selected_inc_key: str | None = None,
) -> go.Figure:
    fig = go.Figure()

    # Layer 1 (underneath): subtle translucent camera context markers
    if show_cameras and not cams_df.empty:
        cam_custom = [f"cam:{cid}" for cid in cams_df["camera_id"].tolist()]
        cam_hover = [
            f"<b>Cámara CCTV: {r['camera_name']}</b><br>"
            f"Vía: {r['road']} · Provincia: {r['province']}<br>"
            f"Clic para analizar con YOLOv8n"
            for _, r in cams_df.iterrows()
        ]
        fig.add_trace(
            go.Scattermap(
                lat=cams_df["latitude"],
                lon=cams_df["longitude"],
                mode="markers",
                name=f"Cámaras CCTV ({len(cams_df)})",
                marker={"size": 7, "color": "#0284c7", "opacity": 0.45},
                customdata=cam_custom,
                hovertext=cam_hover,
                hoverinfo="text",
            )
        )

    # Layer 2: active selection halo ring
    if selected_inc_key and not geo.empty:
        sel_pt = geo[geo["inc_key"] == selected_inc_key]
        if not sel_pt.empty:
            fig.add_trace(
                go.Scattermap(
                    lat=sel_pt["lat"],
                    lon=sel_pt["lon"],
                    mode="markers",
                    marker={"size": 24, "color": "rgba(37, 99, 235, 0.26)"},
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

    # Layer 3 (on top): crisp white halo + vivid incidence markers per severity
    if not geo.empty:
        fig.add_trace(
            go.Scattermap(
                lat=geo["lat"],
                lon=geo["lon"],
                mode="markers",
                marker={"size": 17, "color": "#ffffff", "opacity": 0.9},
                hoverinfo="skip",
                showlegend=False,
            )
        )

    for sev in ["BAJA", "MEDIA", "ALTA"]:
        sub = geo[geo["Prediccion"] == sev]
        if sub.empty:
            continue
        custom = [f"inc:{k}" for k in sub["inc_key"].tolist()]
        hover = [
            f"<b>{r['Carretera']} ({r['Provincia']})</b><br>"
            f"Tipo: {r['Tipo']} · Causa: {r['Causa']}<br>"
            f"Oficial: {r['Nivel oficial']} | Predicho: {r['Prediccion']} "
            f"({r['Confianza (%)']:.1f}%)"
            for _, r in sub.iterrows()
        ]
        fig.add_trace(
            go.Scattermap(
                lat=sub["lat"],
                lon=sub["lon"],
                mode="markers",
                name=f"Incidencia {sev}",
                marker={"size": 12, "color": SEVERITY_COLORS[sev], "opacity": 0.96},
                customdata=custom,
                hovertext=hover,
                hoverinfo="text",
            )
        )

    fig.update_layout(
        map={
            "style": "carto-positron",
            "center": {"lat": 43.06, "lon": -2.62},
            "zoom": 8.05,
        }
    )
    apply_clean_plotly_layout(fig, height=500, legend_below=True)
    return fig


def render_live_traffic(model_info: dict[str, Any]) -> None:
    """Render live Open Data Euskadi map, camera pins, XAI inspector, and comparison table."""
    _ = model_info
    df, err = fetch_and_score_live_incidences(max_pages=30)
    if err:
        st.error(err)
        return
    if df.empty:
        st.info("Open Data Euskadi no devolvió incidencias activas en este instante.")
        return

    # Balanced filter bar without clipped checkbox labels
    f1, f2, f3, f4, f5 = st.columns([0.9, 1.75, 1.35, 1.05, 0.75])
    provs = ["Todas"] + sorted(df["Provincia"].dropna().unique().tolist())
    sel_prov = f1.selectbox("Provincia", provs)
    sel_scope = f2.selectbox("Alcance", SCOPE_OPTIONS)
    sel_focus = f3.selectbox("Foco", FOCUS_OPTIONS)
    show_cameras = f4.checkbox("Mostrar cámaras", value=True)
    if f5.button("Refrescar", width="stretch"):
        fetch_and_score_live_incidences.clear()
        fetch_active_cameras.clear()
        fetch_nearest_camera_analysis.clear()
        fetch_camera_analysis_by_id.clear()
        fetch_incidence_explanation.clear()
        fetch_live_datex2_records.clear()
        load_incidence_snapshot.clear()
        st.rerun()

    filtered = df.copy()
    if sel_scope == SCOPE_OPTIONS[0]:
        filtered = filtered[filtered["Tipo"].isin(UNPLANNED_INCIDENCE_TYPES)]
    elif sel_scope == SCOPE_OPTIONS[1]:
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

    cams_df = fetch_active_cameras() if show_cameras else pd.DataFrame()
    if show_cameras and not cams_df.empty and sel_prov != "Todas":
        cams_df = cams_df[cams_df["province"] == sel_prov].reset_index(drop=True)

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
            "Avisos sin nivel oficial",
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

    if filtered.empty and cams_df.empty:
        st.info("No hay incidencias ni cámaras que coincidan con los filtros seleccionados.")
        return

    if filtered.empty:
        st.info(
            "Sin incidencias imprevistas activas con los filtros actuales; cambia 'Alcance' "
            "para revisar obras planificadas o clica cualquier cámara en el mapa."
        )

    geo = filtered.dropna(subset=["lat", "lon"]).reset_index(drop=True)
    inspect_df = geo if not geo.empty else filtered

    keys_list = inspect_df["inc_key"].tolist()
    if keys_list and st.session_state.get("inc_selector") not in keys_list:
        st.session_state["inc_selector"] = _pick_default_inc_key(inspect_df)

    # Main interactive workspace: map (underneath cameras + top halo incidences) + right inspector
    col_map, col_inspector = st.columns([1.22, 1])
    with col_map:
        st.markdown("#### Mapa de incidencias y cámaras activas")
        if geo.empty and cams_df.empty:
            st.info("Ninguna de las incidencias filtradas incluye coordenadas GPS.")
        else:
            fig_map = _build_map_figure(
                geo,
                cams_df,
                show_cameras=show_cameras,
                selected_inc_key=st.session_state.get("inc_selector"),
            )
            event = st.plotly_chart(
                fig_map,
                key="live_inc_map",
                on_select="rerun",
                selection_mode="points",
                width="stretch",
            )
            st.caption(
                "Haz clic en una incidencia (punto con halo blanco) o en una cámara azul "
                "para inspeccionar factores XAI y detecciones YOLOv8n."
            )

            clicked_token = _extract_clicked_token(event)
            if clicked_token and clicked_token != st.session_state.get("last_map_token"):
                st.session_state["last_map_token"] = clicked_token
                if clicked_token.startswith("inc:"):
                    inc_k = clicked_token.split("inc:", 1)[1]
                    if inc_k in set(geo["inc_key"].tolist()):
                        st.session_state["inc_selector"] = inc_k
                        st.session_state["selected_cam_override"] = None
                        st.rerun()
                elif clicked_token.startswith("cam:"):
                    cam_id = clicked_token.split("cam:", 1)[1]
                    st.session_state["selected_cam_override"] = cam_id
                    st.rerun()

    with col_inspector:
        st.markdown("#### Inspector predictivo y verificación visual")
        if inspect_df.empty:
            override_cam_id = st.session_state.get("selected_cam_override")
            if override_cam_id:
                _render_visual_inspector(pd.Series({"lat": None, "lon": None}))
            else:
                st.info("Clica una cámara en el mapa o amplía 'Alcance' para inspeccionar avisos.")
            return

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

        if str(sel_row["Tipo"]) in ROUTINE_TYPES:
            st.warning(
                "Aviso fuera de distribución del modelo: el clasificador excluye "
                "'Puertos de montaña' y 'Vialidad invernal' del entrenamiento, por lo que "
                "su predicción en este tipo no está calibrada."
            )

        conf_pct = float(sel_row["Confianza (%)"])
        clue = _clarity_cue(conf_pct)
        pred_sev = str(sel_row["Prediccion"])

        xai_factors = fetch_incidence_explanation(
            str(sel_row["inc_key"]),
            str(sel_row["payload_json"]),
        )
        bars_html = probability_bars_html(
            float(sel_row["prob_baja"]),
            float(sel_row["prob_media"]),
            float(sel_row["prob_alta"]),
            pred_sev,
        )
        xai_html = explanation_chips_html(xai_factors)

        dx_records = fetch_live_datex2_records()
        dx_match = match_datex2_to_incidence(
            str(sel_row.get("Carretera") or ""),
            sel_row.get("lat"),
            sel_row.get("lon"),
            str(sel_row.get("Provincia") or ""),
            dx_records,
        )
        dx_txt = format_datex2_summary_es(dx_match)

        osm_idx = get_osm_road_index()
        osm_match = (
            osm_idx.lookup(
                sel_row.get("lat"),
                sel_row.get("lon"),
                road_clean=str(sel_row.get("Carretera") or ""),
            )
            if osm_idx is not None
            else {}
        )
        osm_txt = format_osm_summary_es(osm_match)

        context_lines: list[str] = []
        if dx_txt:
            context_lines.append(
                f"<strong>Detalle oficial DT-GV (DATEX II):</strong> {html.escape(dx_txt)}"
            )
        if osm_txt:
            context_lines.append(f"<strong>Geometría vía (OSM):</strong> {html.escape(osm_txt)}")
        context_html = (
            '<div class="info-callout" style="margin-top:0.55rem;font-size:0.8rem;">'
            + "<br>".join(context_lines)
            + "</div>"
            if context_lines
            else ""
        )

        st.markdown(
            f"""
            <div class="section-card">
              <div style="display:flex;justify-content:space-between;align-items:center;
                          gap:0.5rem;flex-wrap:wrap;">
                <div>
                  <span style="font-size:1.06rem;font-weight:700;color:#0f172a;">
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
              {bars_html}
              {context_html}
              {xai_html}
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
            title="Distribución de severidad predicha",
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

    # Recent automatic first-seen (t0) snapshots log
    recent_snaps = load_recent_snapshots(limit=8)
    with st.expander("Últimas capturas automáticas (t0) y estado de aviso", expanded=False):
        if recent_snaps.empty:
            st.info(
                "Sin capturas t0 registradas todavía. DAG `04_capture_live_snapshots` cada 10m."
            )
        else:
            st.dataframe(recent_snaps, width="stretch", hide_index=True)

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
    st.caption(
        "Atribución de datos: © OpenStreetMap contributors (ODbL) para geometría vial · "
        "Open Data Euskadi / Trafikoa · NAP DGT (DT-GV DATEX II v1.0)."
    )
