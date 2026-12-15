"""View 1: Bento Control Center (Symmetric Map + XAI + Full-width CCTV t0/Live + Queue)."""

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
    ROUTINE_OOD_TYPES,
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
    context_applied_html,
    explanation_tornado_html,
    kpi_card_html,
    probability_bars_html,
    severity_badge_html,
)
from traffic_mlops.ingestion.datex2_client import (
    format_datex2_summary_es,
    match_datex2_to_incidence,
)
from traffic_mlops.ingestion.osm_loader import format_osm_summary_es

SCOPE_OPTIONS = [
    "Imprevistos (Accidente / Seguridad / Clima)",
    "Incluir obras planificadas",
    "Todo (incluye boletines rutinarios)",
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


def _extract_selected_row_idx(table_event: Any) -> int | None:
    if table_event is None:
        return None
    sel = (
        table_event.get("selection")
        if isinstance(table_event, dict)
        else getattr(table_event, "selection", None)
    )
    if not sel:
        return None
    rows = sel.get("rows") if isinstance(sel, dict) else getattr(sel, "rows", None)
    if rows:
        return int(rows[0])
    return None


def _clarity_cue(confidence_pct: float) -> str:
    if confidence_pct >= 75.0:
        return "Alta certeza"
    if confidence_pct >= 55.0:
        return "Caso intermedio"
    return "Caso ambiguo"


def _pick_default_inc_key(geo: pd.DataFrame) -> str:
    road_non_routine = geo[~geo["Tipo"].isin(ROUTINE_OOD_TYPES)]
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


def _build_map_figure(
    geo: pd.DataFrame,
    cams_df: pd.DataFrame,
    show_cameras: bool,
    selected_inc_key: str | None = None,
) -> go.Figure:
    fig = go.Figure()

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

    if selected_inc_key and not geo.empty:
        sel_pt = geo[geo["inc_key"] == selected_inc_key]
        if not sel_pt.empty:
            fig.add_trace(
                go.Scattermap(
                    lat=sel_pt["lat"],
                    lon=sel_pt["lon"],
                    mode="markers",
                    marker={"size": 25, "color": "rgba(37, 99, 235, 0.28)"},
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

    if not geo.empty:
        fig.add_trace(
            go.Scattermap(
                lat=geo["lat"],
                lon=geo["lon"],
                mode="markers",
                marker={"size": 17, "color": "#ffffff", "opacity": 0.92},
                hoverinfo="skip",
                showlegend=False,
            )
        )

    trace_defs = [
        ("RUTINARIO", "Boletín rutinario"),
        ("BAJA", "Incidencia BAJA"),
        ("MEDIA", "Incidencia MEDIA"),
        ("ALTA", "Incidencia ALTA"),
    ]
    for sev, trace_name in trace_defs:
        sub = geo[geo["Prediccion"] == sev]
        if sub.empty:
            continue
        custom = [f"inc:{k}" for k in sub["inc_key"].tolist()]
        hover = [
            f"<b>{r['Carretera']} ({r['Provincia']})</b><br>"
            f"Tipo: {r['Tipo']} · Causa: {r['Causa']}<br>"
            f"Oficial: {r['Nivel oficial']} | Modelo: {r['Prediccion']} "
            f"({r['Confianza (%)']:.1f}%)"
            for _, r in sub.iterrows()
        ]
        fig.add_trace(
            go.Scattermap(
                lat=sub["lat"],
                lon=sub["lon"],
                mode="markers",
                name=trace_name,
                marker={"size": 12 if sev != "RUTINARIO" else 9, "color": SEVERITY_COLORS[sev]},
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
    apply_clean_plotly_layout(fig, height=485, legend_below=True)
    return fig


def _query_live_camera(
    row: pd.Series,
    override_cam_id: str | None,
    radius_km: float,
) -> tuple[bool, Any]:
    if override_cam_id:
        return fetch_camera_analysis_by_id(str(override_cam_id))
    lat, lon = row.get("lat"), row.get("lon")
    if lat is None or lon is None or pd.isna(lat) or pd.isna(lon):
        return True, {"found": False, "reason": "Sin coordenadas GPS en esta incidencia."}
    return fetch_nearest_camera_analysis(float(lat), float(lon), max_km=float(radius_km))


def _camera_header_html(
    title: str,
    subtitle: str,
    traffic_lbl: str,
    light_lbl: str,
    vis_lbl: str,
) -> str:
    return (
        '<div class="section-card" style="padding:0.72rem 0.9rem;margin-bottom:0.55rem;">'
        f'<div style="font-weight:700;color:#0f172a;font-size:0.9rem;">{html.escape(title)}</div>'
        f'<div style="color:#475569;font-size:0.79rem;margin-top:0.15rem;">{subtitle}</div>'
        '<div style="color:#0f172a;font-size:0.8rem;margin-top:0.35rem;">'
        f"Tráfico visual: <strong>{html.escape(traffic_lbl or '-')}</strong> "
        f"&nbsp;|&nbsp; Luz: {html.escape(light_lbl or '-')} "
        f"&nbsp;|&nbsp; Visibilidad: {html.escape(vis_lbl or '-')}"
        "</div></div>"
    )


def _render_cctv_station(row: pd.Series) -> None:
    """Render full-width CCTV & YOLOv8n Bento row (eliminating sidebar/map whitespace)."""
    with st.container(border=True):
        h_left, h_rad, h_ref, h_back = st.columns(
            [2.2, 1.0, 0.75, 1.05], vertical_alignment="bottom"
        )
        h_left.markdown(
            '<div class="bento-head">Estación visual CCTV y verificación YOLOv8n</div>',
            unsafe_allow_html=True,
        )
        radius_km = h_rad.selectbox(
            "Radio CCTV",
            [2.0, 3.0, 5.0, 10.0],
            index=1,
            format_func=lambda v: f"Radio {v:.0f} km",
            label_visibility="collapsed",
        )
        if h_ref.button("Refrescar foto", width="stretch"):
            fetch_nearest_camera_analysis.clear()
            fetch_camera_analysis_by_id.clear()
            load_incidence_snapshot.clear()

        override_cam_id = st.session_state.get("selected_cam_override")
        if override_cam_id:
            if h_back.button("Volver a incidencia", width="stretch"):
                st.session_state["selected_cam_override"] = None
                st.rerun()
        else:
            h_back.markdown(
                '<div style="font-size:0.75rem;color:#64748b;text-align:right;'
                'padding-bottom:0.45rem;">Evidencia t0 + directo</div>',
                unsafe_allow_html=True,
            )

        inc_id = str(row.get("incidence_id") or "")
        snapshot = None if override_cam_id else load_incidence_snapshot(inc_id)

        if snapshot:
            mode = st.segmented_control(
                "Modo visual CCTV",
                [
                    "Comparativa: Inicio (t0) vs Ahora",
                    "Captura inicial (t0) · Original vs YOLO",
                    "Cámara en directo · Original vs YOLO",
                ],
                default="Comparativa: Inicio (t0) vs Ahora",
                selection_mode="single",
                required=True,
                key=f"cctv_mode_{inc_id}",
                label_visibility="collapsed",
            )
            mode = mode or "Comparativa: Inicio (t0) vs Ahora"

            if mode == "Comparativa: Inicio (t0) vs Ahora":
                with st.spinner("Sincronizando captura inicial (t0) y cámara en directo..."):
                    ok_cam, cam_data = _query_live_camera(row, None, float(radius_km))

                c_meta, c_t0, c_live = st.columns([0.85, 1.25, 1.25], gap="medium")
                with c_meta:
                    ts_txt = _format_madrid_ts(snapshot.get("captured_at"))
                    cam_name = str(snapshot.get("camera_name") or snapshot.get("camera_id") or "-")
                    dist_t0 = snapshot.get("distance_km")
                    st.markdown(
                        _camera_header_html(
                            cam_name,
                            (
                                f"{html.escape(str(snapshot.get('road') or '-'))} · "
                                f"a <strong>{dist_t0} km</strong><br>"
                                f"Inicio t0: <strong>{html.escape(ts_txt)} (local)</strong>"
                            ),
                            str(snapshot.get("traffic_label") or "-"),
                            str(snapshot.get("light_label") or "-"),
                            str(snapshot.get("visibility_label") or "-"),
                        ),
                        unsafe_allow_html=True,
                    )
                    m1, m2 = st.columns(2)
                    m1.metric("Vehículos (t0)", int(snapshot.get("vehicle_count") or 0))
                    live_cnt = (
                        int((cam_data.get("yolo") or {}).get("vehicle_count") or 0)
                        if ok_cam and isinstance(cam_data, dict) and cam_data.get("found")
                        else "-"
                    )
                    m2.metric("Vehículos (Ahora)", live_cnt)
                    m3, m4 = st.columns(2)
                    m3.metric("Coches (t0)", int(snapshot.get("cars") or 0))
                    m4.metric("Pesados (t0)", int(snapshot.get("heavy_vehicles") or 0))

                with c_t0:
                    ts_t0 = _format_madrid_ts(snapshot.get("captured_at"))
                    st.caption(f"Captura inicial t0 archivada en MinIO ({ts_t0})")
                    t0_yolo = download_s3_image_bytes(snapshot.get("annotated_s3_uri"))
                    t0_orig = download_s3_image_bytes(snapshot.get("original_s3_uri"))
                    img_t0 = t0_yolo or t0_orig
                    if img_t0:
                        st.image(img_t0, width="stretch")
                    else:
                        st.info("Imagen t0 no disponible en MinIO.")

                with c_live:
                    st.caption("Estado actual en directo (YOLOv8n)")
                    if ok_cam and isinstance(cam_data, dict) and cam_data.get("found"):
                        live_b64 = cam_data.get("annotated_image_b64") or cam_data.get(
                            "original_image_b64"
                        )
                        if live_b64:
                            st.image(base64.b64decode(live_b64), width="stretch")
                        else:
                            st.info("Frame en directo no disponible.")
                    else:
                        st.info("Cámara sin imagen en directo en este instante.")
                return

            if mode == "Captura inicial (t0) · Original vs YOLO":
                c_meta, c_orig, c_yolo = st.columns([0.85, 1.25, 1.25], gap="medium")
                with c_meta:
                    ts_txt = _format_madrid_ts(snapshot.get("captured_at"))
                    cam_name = str(snapshot.get("camera_name") or snapshot.get("camera_id") or "-")
                    st.markdown(
                        _camera_header_html(
                            cam_name,
                            (
                                f"{html.escape(str(snapshot.get('road') or '-'))} · "
                                f"a <strong>{snapshot.get('distance_km')} km</strong><br>"
                                f"Captura t0: <strong>{html.escape(ts_txt)} (local)</strong>"
                            ),
                            str(snapshot.get("traffic_label") or "-"),
                            str(snapshot.get("light_label") or "-"),
                            str(snapshot.get("visibility_label") or "-"),
                        ),
                        unsafe_allow_html=True,
                    )
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Vehículos", int(snapshot.get("vehicle_count") or 0))
                    m2.metric("Coches", int(snapshot.get("cars") or 0))
                    m3.metric("Pesados", int(snapshot.get("heavy_vehicles") or 0))
                orig_bytes = download_s3_image_bytes(snapshot.get("original_s3_uri"))
                yolo_bytes = download_s3_image_bytes(snapshot.get("annotated_s3_uri"))
                with c_orig:
                    st.caption("Original (t0)")
                    if orig_bytes:
                        st.image(orig_bytes, width="stretch")
                with c_yolo:
                    st.caption("Detecciones YOLOv8n (t0)")
                    if yolo_bytes:
                        st.image(yolo_bytes, width="stretch")
                return

        # Live camera mode (either no t0 snapshot, direct camera override, or 3rd mode selected)
        with st.spinner("Consultando cámara CCTV y analizando con YOLOv8n..."):
            ok_cam, cam_data = _query_live_camera(row, override_cam_id, float(radius_km))

        if not ok_cam or not isinstance(cam_data, dict):
            st.warning("Servicio de visión YOLO (:8001) no disponible en este instante.")
            return

        if not cam_data.get("found"):
            reason = cam_data.get("reason") or (
                f"Sin cámara pública con imagen activa a menos de {radius_km:.0f} km. "
                "Amplía el radio arriba o haz clic en cualquier punto azul del mapa."
            )
            st.info(reason)
            return

        labels = cam_data.get("labels") or {}
        yolo = cam_data.get("yolo") or {}
        cam_name = str(cam_data.get("camera_name") or cam_data.get("camera_id") or "Cámara CCTV")
        dist_txt = (
            "Selección directa en el mapa"
            if override_cam_id
            else f"a <strong>{cam_data.get('distance_km')} km</strong> de la incidencia"
        )

        c_meta, c_orig, c_yolo = st.columns([0.85, 1.25, 1.25], gap="medium")
        with c_meta:
            st.markdown(
                _camera_header_html(
                    cam_name,
                    (
                        f"{html.escape(str(cam_data.get('road') or '-'))} · "
                        f"{html.escape(str(cam_data.get('province') or '-'))} · {dist_txt}"
                    ),
                    str(labels.get("trafico") or "-"),
                    str(labels.get("luz") or "-"),
                    str(labels.get("visibilidad") or "-"),
                ),
                unsafe_allow_html=True,
            )
            m1, m2, m3 = st.columns(3)
            m1.metric("Vehículos", int(yolo.get("vehicle_count") or 0))
            m2.metric("Coches", int(yolo.get("cars") or 0))
            m3.metric("Pesados", int(yolo.get("heavy_vehicles") or 0))
            if inc_id and not snapshot and not override_cam_id:
                st.caption("Sin captura inicial t0 archivada en MinIO aún para esta incidencia.")

        orig_b64 = cam_data.get("original_image_b64")
        yolo_b64 = cam_data.get("annotated_image_b64")
        with c_orig:
            st.caption("Captura original CCTV")
            if orig_b64:
                st.image(base64.b64decode(orig_b64), width="stretch")
        with c_yolo:
            roi_txt = " (enfoque ROI)" if yolo.get("roi_assisted") else ""
            st.caption(f"Detecciones YOLOv8n{roi_txt}")
            if yolo_b64:
                st.image(base64.b64decode(yolo_b64), width="stretch")


def render_live_traffic(model_info: dict[str, Any]) -> None:
    """Render live Open Data Euskadi Bento Control Center."""
    _ = model_info
    df, err = fetch_and_score_live_incidences(max_pages=35)
    if err:
        st.error(err)
        return
    if df.empty:
        st.info("Open Data Euskadi no devolvió incidencias activas en este instante.")
        return

    # Row 1: Pixel-aligned filter bar + 4 compact KPIs
    f1, f2, f3, f4, f5 = st.columns(
        [0.85, 1.85, 1.45, 0.95, 0.8],
        vertical_alignment="bottom",
    )
    provs = ["Todas"] + sorted(df["Provincia"].dropna().unique().tolist())
    sel_prov = f1.selectbox("Provincia", provs)
    sel_scope = f2.selectbox("Alcance", SCOPE_OPTIONS)
    sel_focus = f3.selectbox("Foco", FOCUS_OPTIONS)
    show_cameras = f4.toggle("Cámaras", value=True)
    if f5.button("Actualizar", width="stretch"):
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
        filtered = filtered[~filtered["Tipo"].isin(ROUTINE_OOD_TYPES)]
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

    total_n = len(filtered)
    in_domain = filtered[filtered["Prediccion"] != "RUTINARIO"]
    unlabeled_n = int(filtered["Oficial"].isna().sum()) if total_n else 0
    med_alta = (
        int(in_domain["Prediccion"].isin(["MEDIA", "ALTA"]).sum()) if not in_domain.empty else 0
    )
    labeled = in_domain[in_domain["Oficial"].notna()]
    acc_txt = (
        f"{float((labeled['Estado'] == 'Coincide').mean()) * 100:.1f}%"
        if not labeled.empty
        else "Sin etiquetas"
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        kpi_card_html("Incidencias visibles", str(total_n), f"{len(in_domain)} puntuadas por API"),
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
            f"{(med_alta / max(len(in_domain), 1) * 100):.0f}% en dominio"
            if not in_domain.empty
            else "0%",
        ),
        unsafe_allow_html=True,
    )
    k4.markdown(
        kpi_card_html(
            "Acierto en etiquetadas",
            acc_txt,
            f"{len(labeled)} incidencias evaluables",
        ),
        unsafe_allow_html=True,
    )

    if filtered.empty and cams_df.empty:
        st.info("No hay incidencias ni cámaras que coincidan con los filtros seleccionados.")
        return

    geo = filtered.dropna(subset=["lat", "lon"]).reset_index(drop=True)
    inspect_df = geo if not geo.empty else filtered
    keys_list = inspect_df["inc_key"].tolist()
    pending_inc = st.session_state.pop("pending_inc_selector", None)
    if pending_inc and pending_inc in keys_list:
        st.session_state["inc_selector"] = pending_inc
    elif keys_list and st.session_state.get("inc_selector") not in keys_list:
        st.session_state["inc_selector"] = _pick_default_inc_key(inspect_df)

    # Row 2: Height-matched Geospatial + XAI Diagnostics Bento Pair (NO photos here)
    col_map, col_diag = st.columns([1.3, 1.0], gap="medium")

    with col_map:
        with st.container(border=True):
            st.markdown(
                '<div class="bento-head">Mapa operativo de incidencias y red CCTV</div>',
                unsafe_allow_html=True,
            )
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
                    "Clica una incidencia (halo blanco) o una cámara azul para actualizar "
                    "el diagnóstico XAI y la estación visual inferior."
                )
                clicked_token = _extract_clicked_token(event)
                if clicked_token is None:
                    st.session_state["last_map_token"] = None
                elif clicked_token != st.session_state.get("last_map_token"):
                    st.session_state["last_map_token"] = clicked_token
                    if clicked_token.startswith("inc:"):
                        inc_k = clicked_token.split("inc:", 1)[1]
                        if inc_k in set(geo["inc_key"].tolist()):
                            st.session_state["pending_inc_selector"] = inc_k
                            st.session_state["selected_cam_override"] = None
                            st.rerun()
                    elif clicked_token.startswith("cam:"):
                        cam_id = clicked_token.split("cam:", 1)[1]
                        st.session_state["selected_cam_override"] = cam_id
                        st.rerun()

    sel_row: pd.Series | None = None
    with col_diag:
        with st.container(border=True):
            st.markdown(
                '<div class="bento-head">Diagnóstico predictivo y explicabilidad XAI</div>',
                unsafe_allow_html=True,
            )
            if inspect_df.empty:
                st.info(
                    "Amplía 'Alcance' para inspeccionar avisos o selecciona una cámara en el mapa."
                )
            else:
                labels_by_key = {
                    str(r["inc_key"]): (
                        f"{r['Carretera']} ({r['Provincia']}) · {r['Tipo']} "
                        f"— {r['Prediccion']}"
                        + (f" {r['Confianza (%)']:.0f}%" if r["Prediccion"] != "RUTINARIO" else "")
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
                pred_sev = str(sel_row["Prediccion"])
                conf_pct = float(sel_row["Confianza (%)"])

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

                if pred_sev == "RUTINARIO":
                    bars_html = ""
                    xai_html = ""
                    ctx_html = ""
                    conf_line = "Excluido del scoring ML (boletín estacional/puerto)"
                else:
                    xai_factors, ctx_applied = fetch_incidence_explanation(
                        str(sel_row["inc_key"]),
                        str(sel_row["payload_json"]),
                    )
                    bars_html = probability_bars_html(
                        float(sel_row["prob_baja"]),
                        float(sel_row["prob_media"]),
                        float(sel_row["prob_alta"]),
                        pred_sev,
                    )
                    xai_html = explanation_tornado_html(xai_factors, predicted_sev=pred_sev)
                    ctx_html = context_applied_html(ctx_applied)
                    conf_line = (
                        f"Confianza: <strong>{conf_pct:.1f}%</strong> ({_clarity_cue(conf_pct)})"
                    )

                context_lines: list[str] = []
                if dx_txt:
                    context_lines.append(
                        f"<strong>Detalle oficial DT-GV (DATEX II):</strong> {html.escape(dx_txt)}"
                    )
                if osm_txt and pred_sev == "RUTINARIO":
                    context_lines.append(
                        f"<strong>Geometría vía (OSM):</strong> {html.escape(osm_txt)}"
                    )
                callout_html = (
                    '<div class="info-callout" style="margin-top:0.5rem;">'
                    + "<br>".join(context_lines)
                    + "</div>"
                    if context_lines
                    else ""
                )

                st.markdown(
                    f"""
                    <div class="section-card" style="margin-bottom:0.25rem;">
                      <div style="display:flex;justify-content:space-between;align-items:center;
                                  gap:0.5rem;flex-wrap:wrap;">
                        <div>
                          <span style="font-size:1.05rem;font-weight:700;color:#0f172a;">
                            {html.escape(str(sel_row["Carretera"]))}
                          </span>
                          <span style="color:#64748b;font-size:0.83rem;">
                            · {html.escape(str(sel_row["Provincia"]))} ·
                            {html.escape(str(sel_row["Municipio"]))}
                          </span>
                        </div>
                        <div>{severity_badge_html(pred_sev)}</div>
                      </div>
                      <div style="color:#475569;font-size:0.81rem;margin-top:0.35rem;
                                  line-height:1.45;">
                        <strong>{html.escape(str(sel_row["Tipo"]))}</strong>
                        ({html.escape(str(sel_row["Causa"]))}) ·
                        Sentido: {html.escape(str(sel_row["Sentido"]))} ·
                        Inicio: {html.escape(str(sel_row["Fecha"] or "-"))}<br>
                        Nivel oficial:
                        <strong>{html.escape(str(sel_row["Nivel oficial"]))}</strong> ·
                        {conf_line}
                      </div>
                      {bars_html}
                      {xai_html}
                      {ctx_html}
                      {callout_html}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if pred_sev == "RUTINARIO":
                    st.info(
                        "Boletín rutinario fuera de distribución: puertos de montaña y "
                        "vialidad invernal se excluyen del modelo para evitar deriva espuria."
                    )

    # Row 3: Full-width CCTV Station (zero whitespace!)
    if sel_row is not None:
        _render_cctv_station(sel_row)
    elif st.session_state.get("selected_cam_override"):
        _render_cctv_station(pd.Series({"lat": None, "lon": None}))

    # Row 4: Interactive Queue + Snapshots + Distribution Tabs
    tab_queue, tab_snaps, tab_stats = st.tabs(
        [
            "Cola interactiva de incidencias",
            "Capturas automáticas (t0) y alertas Telegram",
            "Distribución por severidad y provincia",
        ]
    )

    with tab_queue:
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
        table_event = st.dataframe(
            filtered[cols],
            width="stretch",
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            key="live_table_sel",
        )
        picked_idx = _extract_selected_row_idx(table_event)
        if picked_idx is None:
            st.session_state["last_table_token"] = None
        elif 0 <= picked_idx < len(filtered):
            picked_key = str(filtered.iloc[picked_idx]["inc_key"])
            if picked_key != st.session_state.get("last_table_token") and picked_key in set(
                keys_list
            ):
                st.session_state["last_table_token"] = picked_key
                st.session_state["pending_inc_selector"] = picked_key
                st.session_state["selected_cam_override"] = None
                st.rerun()

    with tab_snaps:
        recent_snaps = load_recent_snapshots(limit=10)
        if recent_snaps.empty:
            st.info(
                "Sin capturas t0 registradas todavía. DAG `04_capture_live_snapshots` cada 10m."
            )
        else:
            st.dataframe(recent_snaps, width="stretch", hide_index=True)

    with tab_stats:
        c_sev, c_prov = st.columns(2)
        with c_sev:
            sev_order = [
                s
                for s in ("BAJA", "MEDIA", "ALTA", "RUTINARIO")
                if s in set(filtered["Prediccion"])
            ]
            if not sev_order:
                sev_order = ["BAJA", "MEDIA", "ALTA"]
            sev_counts = (
                filtered["Prediccion"].value_counts().reindex(sev_order, fill_value=0).reset_index()
            )
            sev_counts.columns = ["Severidad", "Incidencias"]
            fig_sev = px.bar(
                sev_counts,
                x="Severidad",
                y="Incidencias",
                color="Severidad",
                color_discrete_map=SEVERITY_COLORS,
                title="Distribución de severidad estimada",
            )
            apply_clean_plotly_layout(fig_sev, height=250, legend_below=False)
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
            apply_clean_plotly_layout(fig_prov, height=250, legend_below=False)
            st.plotly_chart(fig_prov, width="stretch")

    st.caption(
        "Atribución de datos: © OpenStreetMap contributors (ODbL) para geometría vial · "
        "Open Data Euskadi / Trafikoa · NAP DGT (DT-GV DATEX II v1.0)."
    )
