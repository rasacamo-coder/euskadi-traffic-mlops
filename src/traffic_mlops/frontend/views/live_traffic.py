"""View 1: Task-first Control Center centered on verifying accidents on CCTV cameras."""

from __future__ import annotations

import base64
import html
from typing import Any

import pandas as pd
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
    img_data_uri_html,
    open_hd_photo_dialog,
    probability_bars_html,
    severity_badge_html,
)
from traffic_mlops.ingestion.datex2_client import (
    format_datex2_summary_es,
    match_datex2_to_incidence,
)
from traffic_mlops.ingestion.osm_loader import format_osm_summary_es

WORK_AND_CONGESTION_TYPES = {"Obras", "Retención", "Otras incidencias", "Evento"}
SCOPE_CHOICES = [
    "Imprevistos",
    "Accidentes",
    "Obras y otros",
    "Todos con cámara",
    "Con riesgo",
]
PROV_CHOICES = ["Todas", "BIZKAIA", "GIPUZKOA", "ARABA"]
PROV_LABELS = {"Todas": "Euskadi", "BIZKAIA": "Bizkaia", "GIPUZKOA": "Gipuzkoa", "ARABA": "Araba"}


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


def _format_madrid_ts(raw_ts: Any) -> str:
    if raw_ts is None:
        return "-"
    ts = pd.to_datetime(raw_ts, errors="coerce", utc=True)
    if pd.isna(ts):
        return str(raw_ts)[:16].replace("T", " ")
    return ts.tz_convert("Europe/Madrid").strftime("%d/%m %H:%M")


def _select_label(row: pd.Series) -> str:
    if bool(row.get("has_t0")):
        veh = int(row.get("t0_vehicles") or 0)
        tag = f"[Foto t0 · {veh} veh]" if veh > 0 else "[Foto t0]"
    elif bool(row.get("has_camera")):
        dist = row.get("t0_dist_km")
        tag = f"[Cámara {dist} km]" if dist is not None else "[Con cámara]"
    else:
        tag = "[Sin cámara]"
    pred = str(row.get("Prediccion") or "-")
    conf = float(row.get("Confianza (%)") or 0.0)
    conf_str = f" {conf:.0f}%" if pred != "RUTINARIO" else ""
    return f"{tag} {row['Tipo']} · {row['Carretera']} ({row['Provincia']}) — {pred}{conf_str}"


def _build_focused_map(
    geo: pd.DataFrame,
    cams_df: pd.DataFrame,
    sel_row: pd.Series | None,
    focus_selected: bool,
) -> go.Figure:
    fig = go.Figure()

    if not cams_df.empty:
        cam_custom = [f"cam:{cid}" for cid in cams_df["camera_id"].tolist()]
        cam_hover = [
            f"<b>Cámara CCTV: {r['camera_name']}</b><br>"
            f"Vía: {r['road']} · {r['province']}<br>Clic para ver directo"
            for _, r in cams_df.iterrows()
        ]
        fig.add_trace(
            go.Scattermap(
                lat=cams_df["latitude"],
                lon=cams_df["longitude"],
                mode="markers",
                name=f"Cámaras ({len(cams_df)})",
                marker={"size": 8, "color": "#0284c7", "opacity": 0.55},
                customdata=cam_custom,
                hovertext=cam_hover,
                hoverinfo="text",
            )
        )

    sel_key = str(sel_row["inc_key"]) if sel_row is not None else None
    if sel_key and not geo.empty:
        sel_pt = geo[geo["inc_key"] == sel_key]
        if not sel_pt.empty:
            fig.add_trace(
                go.Scattermap(
                    lat=sel_pt["lat"],
                    lon=sel_pt["lon"],
                    mode="markers",
                    marker={"size": 26, "color": "rgba(37, 99, 235, 0.30)"},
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
                marker={"size": 16, "color": "#ffffff", "opacity": 0.92},
                hoverinfo="skip",
                showlegend=False,
            )
        )

    for sev in ("BAJA", "MEDIA", "ALTA", "RUTINARIO"):
        sub = geo[geo["Prediccion"] == sev]
        if sub.empty:
            continue
        custom = [f"inc:{k}" for k in sub["inc_key"].tolist()]
        hover = [
            f"<b>{r['Tipo']} · {r['Carretera']} ({r['Provincia']})</b><br>"
            f"Causa: {r['Causa']}<br>{r['Evidencia CCTV']}<br>"
            f"Modelo: {r['Prediccion']} ({r['Confianza (%)']:.0f}%)"
            for _, r in sub.iterrows()
        ]
        fig.add_trace(
            go.Scattermap(
                lat=sub["lat"],
                lon=sub["lon"],
                mode="markers",
                name=sev if sev != "RUTINARIO" else "Rutinario",
                marker={"size": 11, "color": SEVERITY_COLORS[sev]},
                customdata=custom,
                hovertext=hover,
                hoverinfo="text",
            )
        )

    center_lat, center_lon, zoom_lvl = 43.06, -2.62, 7.9
    if (
        focus_selected
        and sel_row is not None
        and pd.notna(sel_row.get("lat"))
        and pd.notna(sel_row.get("lon"))
    ):
        center_lat = float(sel_row["lat"])
        center_lon = float(sel_row["lon"])
        zoom_lvl = 11.8

    fig.update_layout(
        map={
            "style": "carto-positron",
            "center": {"lat": center_lat, "lon": center_lon},
            "zoom": zoom_lvl,
        }
    )
    apply_clean_plotly_layout(fig, height=255, legend_below=True)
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
        return True, {"found": False, "reason": "Este aviso no incluye coordenadas GPS."}
    return fetch_nearest_camera_analysis(float(lat), float(lon), max_km=float(radius_km))


def _render_evidence_panel(row: pd.Series) -> None:
    """Right protagonist column: Visual verdict + side-by-side t0/live CCTV photos at eye level."""
    with st.container(border=True):
        h_title, h_rad, h_ref, h_back = st.columns(
            [2.05, 0.88, 0.78, 0.92],
            vertical_alignment="bottom",
        )
        h_title.markdown(
            '<div class="bento-head">Evidencia visual en cámara: ¿se captó afectación?</div>',
            unsafe_allow_html=True,
        )
        radius_km = h_rad.selectbox(
            "Radio CCTV",
            [3.0, 5.0, 10.0],
            index=0,
            format_func=lambda v: f"{v:.0f} km",
            label_visibility="collapsed",
        )
        if h_ref.button("Refrescar", width="stretch"):
            fetch_nearest_camera_analysis.clear()
            fetch_camera_analysis_by_id.clear()
            st.rerun()

        override_cam_id = st.session_state.get("selected_cam_override")
        if override_cam_id:
            if h_back.button("Volver al aviso", width="stretch"):
                st.session_state["selected_cam_override"] = None
                st.rerun()
        else:
            h_back.markdown(
                '<div style="font-size:0.74rem;color:#64748b;text-align:right;'
                'padding-bottom:0.42rem;">YOLOv8n + MinIO</div>',
                unsafe_allow_html=True,
            )

        inc_id = str(row.get("incidence_id") or "")
        snapshot = None if override_cam_id else load_incidence_snapshot(inc_id)

        with st.spinner("Consultando cámara CCTV y análisis YOLOv8n..."):
            ok_cam, cam_data = _query_live_camera(row, override_cam_id, float(radius_km))

        live_found = bool(ok_cam and isinstance(cam_data, dict) and cam_data.get("found"))
        live_yolo = (cam_data.get("yolo") or {}) if live_found else {}
        live_labels = (cam_data.get("labels") or {}) if live_found else {}

        # Verdict Banner
        if snapshot:
            cam_lbl = html.escape(
                str(snapshot.get("camera_name") or snapshot.get("camera_id") or "CCTV")
            )
            dist_lbl = snapshot.get("distance_km")
            t0_veh = int(snapshot.get("vehicle_count") or 0)
            t0_ts = _format_madrid_ts(snapshot.get("captured_at"))
            live_veh_txt = (
                f"{int(live_yolo.get('vehicle_count') or 0)} vehículos ahora"
                if live_found
                else "cámara sin directo ahora"
            )
            st.markdown(
                f"""
                <div class="verdict-banner-ok">
                  <strong>CÁMARA LOCALIZADA CON FOTO INICIAL (t0):</strong> {cam_lbl}
                  (a <strong>{dist_lbl} km</strong> del aviso) ·
                  Captura t0 ({html.escape(t0_ts)}): <strong>{t0_veh} vehículos</strong> →
                  Estado actual: <strong>{html.escape(live_veh_txt)}</strong>
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif live_found:
            cam_lbl = html.escape(
                str(cam_data.get("camera_name") or cam_data.get("camera_id") or "CCTV")
            )
            dist_txt = (
                "Cámara seleccionada directamente en el mapa"
                if override_cam_id
                else f"a <strong>{cam_data.get('distance_km')} km</strong> del suceso"
            )
            live_veh = int(live_yolo.get("vehicle_count") or 0)
            st.markdown(
                f"""
                <div class="verdict-banner-ok">
                  <strong>CÁMARA ACTIVA CERCANA EN DIRECTO:</strong> {cam_lbl} ({dist_txt}) ·
                  Detección actual YOLOv8n: <strong>{live_veh} vehículos</strong>
                  ({html.escape(str(live_labels.get("trafico") or "-"))})
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            reason = (
                cam_data.get("reason") if isinstance(cam_data, dict) else None
            ) or f"No hay cámara pública operativa con imagen real a menos de {radius_km:.0f} km."
            st.markdown(
                f"""
                <div class="verdict-banner-none">
                  <strong>SIN COBERTURA DE CÁMARA EN ESTE PUNTO:</strong>
                  {html.escape(str(reason))} Amplía el radio arriba (5 / 10 km) o selecciona una de
                  las tarjetas con foto de la tira superior.
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Preload available image buffers so HD dialog and inline columns stay consistent
        t0_orig_b = download_s3_image_bytes(snapshot.get("original_s3_uri")) if snapshot else None
        t0_yolo_b = download_s3_image_bytes(snapshot.get("annotated_s3_uri")) if snapshot else None
        live_orig_b64 = cam_data.get("original_image_b64") if live_found else None
        live_yolo_b64 = cam_data.get("annotated_image_b64") if live_found else None
        live_orig_b = base64.b64decode(live_orig_b64) if live_orig_b64 else None
        live_yolo_b = base64.b64decode(live_yolo_b64) if live_yolo_b64 else None

        hd_frames: list[tuple[str, bytes, str]] = []
        if t0_yolo_b and snapshot:
            hd_frames.append(
                (
                    "Inicio t0 · YOLOv8n",
                    t0_yolo_b,
                    f"Captura inicial t0 ({_format_madrid_ts(snapshot.get('captured_at'))}) · "
                    f"{int(snapshot.get('vehicle_count') or 0)} vehículos",
                )
            )
        if t0_orig_b and snapshot:
            hd_frames.append(
                (
                    "Inicio t0 · Original",
                    t0_orig_b,
                    f"Imagen original t0 sin anotaciones "
                    f"({_format_madrid_ts(snapshot.get('captured_at'))})",
                )
            )
        if live_yolo_b:
            hd_frames.append(
                (
                    "Directo · YOLOv8n",
                    live_yolo_b,
                    f"Directo CCTV · {int(live_yolo.get('vehicle_count') or 0)} vehículos "
                    f"({live_labels.get('trafico') or '-'})",
                )
            )
        if live_orig_b:
            hd_frames.append(
                (
                    "Directo · Original",
                    live_orig_b,
                    "Directo CCTV original sin etiquetas",
                )
            )

        t0_best = t0_yolo_b or t0_orig_b
        live_best = live_yolo_b or live_orig_b
        compare_pair: tuple[tuple[str, bytes], tuple[str, bytes]] | None = None
        if t0_best and live_best:
            compare_pair = (
                ("Captura inicial (t0)", t0_best),
                ("Directo actual (YOLOv8n)", live_best),
            )

        cam_heading_name = str(
            (snapshot.get("camera_name") if snapshot else None)
            or (cam_data.get("camera_name") if live_found else None)
            or row.get("nearest_cam_name")
            or "Cámara CCTV"
        )
        hd_headline = (
            f"{row.get('Tipo') or 'Incidencia'} · {row.get('Carretera') or '-'} "
            f"({row.get('Provincia') or '-'})"
        )
        hd_subtitle = f"Cámara: {cam_heading_name} · Causa: {row.get('Causa') or '-'}"

        def _zoom_idx(target_buf: bytes | None) -> int:
            if target_buf is None:
                return 0
            for idx_f, (_lbl, buf, _cap) in enumerate(hd_frames):
                if buf is target_buf:
                    return idx_f
            return 0

        # Photos & Telemetry
        if snapshot:
            mode = st.segmented_control(
                "Modo de vista CCTV",
                [
                    "Comparativa (t0 vs Ahora)",
                    "Inicio t0 (Original vs YOLO)",
                    "Directo (Original vs YOLO)",
                ],
                default="Comparativa (t0 vs Ahora)",
                selection_mode="single",
                required=True,
                key=f"cctv_view_{inc_id}",
                label_visibility="collapsed",
            )
            mode = mode or "Comparativa (t0 vs Ahora)"

            p_left, p_right = st.columns(2, gap="medium")
            if mode == "Comparativa (t0 vs Ahora)":
                with p_left:
                    ts_t0 = _format_madrid_ts(snapshot.get("captured_at"))
                    st.caption(f"Cuando se registró (t0 · {ts_t0})")
                    if t0_best:
                        st.markdown(
                            img_data_uri_html(t0_best, height_px=265, alt="Captura inicial t0"),
                            unsafe_allow_html=True,
                        )
                        if st.button(
                            "Ampliar foto t0 en HD",
                            key=f"zoom_left_cmp_{inc_id}",
                            width="stretch",
                        ):
                            open_hd_photo_dialog(
                                headline=hd_headline,
                                subtitle=hd_subtitle,
                                frames=hd_frames,
                                initial_index=_zoom_idx(t0_best),
                                compare_pair=compare_pair,
                            )
                    else:
                        st.info("Imagen t0 no disponible en MinIO.")

                with p_right:
                    st.caption("Estado actual en directo (YOLOv8n)")
                    if live_best:
                        st.markdown(
                            img_data_uri_html(live_best, height_px=265, alt="Directo YOLO"),
                            unsafe_allow_html=True,
                        )
                        if st.button(
                            "Ampliar directo en HD",
                            key=f"zoom_right_cmp_{inc_id}",
                            width="stretch",
                        ):
                            open_hd_photo_dialog(
                                headline=hd_headline,
                                subtitle=hd_subtitle,
                                frames=hd_frames,
                                initial_index=_zoom_idx(live_best),
                                compare_pair=compare_pair,
                            )
                    else:
                        st.info("Imagen en directo no disponible ahora.")

            elif mode == "Inicio t0 (Original vs YOLO)":
                with p_left:
                    st.caption("Captura original sin etiquetas (t0)")
                    if t0_orig_b:
                        st.markdown(
                            img_data_uri_html(t0_orig_b, height_px=265, alt="Original t0"),
                            unsafe_allow_html=True,
                        )
                        if st.button(
                            "Ampliar original t0 en HD",
                            key=f"zoom_left_t0_{inc_id}",
                            width="stretch",
                        ):
                            open_hd_photo_dialog(
                                headline=hd_headline,
                                subtitle=hd_subtitle,
                                frames=hd_frames,
                                initial_index=_zoom_idx(t0_orig_b),
                                compare_pair=compare_pair,
                            )
                with p_right:
                    st.caption("Detecciones YOLOv8n (t0)")
                    if t0_yolo_b:
                        st.markdown(
                            img_data_uri_html(t0_yolo_b, height_px=265, alt="YOLO t0"),
                            unsafe_allow_html=True,
                        )
                        if st.button(
                            "Ampliar YOLO t0 en HD",
                            key=f"zoom_right_t0_{inc_id}",
                            width="stretch",
                        ):
                            open_hd_photo_dialog(
                                headline=hd_headline,
                                subtitle=hd_subtitle,
                                frames=hd_frames,
                                initial_index=_zoom_idx(t0_yolo_b),
                                compare_pair=compare_pair,
                            )

            else:
                with p_left:
                    st.caption("Directo cámara original")
                    if live_orig_b:
                        st.markdown(
                            img_data_uri_html(live_orig_b, height_px=265, alt="Directo"),
                            unsafe_allow_html=True,
                        )
                        if st.button(
                            "Ampliar directo original en HD",
                            key=f"zoom_left_live_{inc_id}",
                            width="stretch",
                        ):
                            open_hd_photo_dialog(
                                headline=hd_headline,
                                subtitle=hd_subtitle,
                                frames=hd_frames,
                                initial_index=_zoom_idx(live_orig_b),
                                compare_pair=compare_pair,
                            )
                    else:
                        st.info("Cámara sin imagen en directo ahora.")
                with p_right:
                    st.caption("Directo con detecciones YOLOv8n")
                    if live_yolo_b:
                        st.markdown(
                            img_data_uri_html(live_yolo_b, height_px=265, alt="Directo YOLO"),
                            unsafe_allow_html=True,
                        )
                        if st.button(
                            "Ampliar directo YOLO en HD",
                            key=f"zoom_right_live_{inc_id}",
                            width="stretch",
                        ):
                            open_hd_photo_dialog(
                                headline=hd_headline,
                                subtitle=hd_subtitle,
                                frames=hd_frames,
                                initial_index=_zoom_idx(live_yolo_b),
                                compare_pair=compare_pair,
                            )

            t0_v = int(snapshot.get("vehicle_count") or 0)
            now_v = str(int(live_yolo.get("vehicle_count") or 0)) if live_found else "-"
            t0_heavy = int(snapshot.get("heavy_vehicles") or 0)
            now_heavy = str(int(live_yolo.get("heavy_vehicles") or 0)) if live_found else "-"
            vis_txt = (
                f"{live_labels.get('luz') or '-'} · {live_labels.get('visibilidad') or '-'}"
                if live_found
                else f"{snapshot.get('light_label') or '-'} · "
                f"{snapshot.get('visibility_label') or '-'}"
            )
            st.markdown(
                f"""
                <div class="telemetry-grid">
                  <div class="telemetry-cell">
                    <div class="telemetry-lbl">Vehículos en t0</div>
                    <div class="telemetry-val">{t0_v}</div>
                  </div>
                  <div class="telemetry-cell">
                    <div class="telemetry-lbl">Vehículos ahora</div>
                    <div class="telemetry-val">{html.escape(now_v)}</div>
                  </div>
                  <div class="telemetry-cell">
                    <div class="telemetry-lbl">Pesados (t0 / ahora)</div>
                    <div class="telemetry-val">{t0_heavy} / {html.escape(now_heavy)}</div>
                  </div>
                  <div class="telemetry-cell">
                    <div class="telemetry-lbl">Condición visual</div>
                    <div class="telemetry-val" style="font-size:0.78rem;font-family:Inter;">
                      {html.escape(vis_txt)}
                    </div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            return

        if live_found:
            p_left, p_right = st.columns(2, gap="medium")
            with p_left:
                st.caption("Captura original CCTV")
                if live_orig_b:
                    st.markdown(
                        img_data_uri_html(live_orig_b, height_px=265, alt="CCTV"),
                        unsafe_allow_html=True,
                    )
                    if st.button(
                        "Ampliar foto original en HD",
                        key=f"zoom_left_only_{inc_id}_{override_cam_id or 'auto'}",
                        width="stretch",
                    ):
                        open_hd_photo_dialog(
                            headline=hd_headline,
                            subtitle=hd_subtitle,
                            frames=hd_frames,
                            initial_index=_zoom_idx(live_orig_b),
                        )
            with p_right:
                roi_txt = " (con enfoque ROI)" if live_yolo.get("roi_assisted") else ""
                st.caption(f"Detecciones YOLOv8n{roi_txt}")
                if live_yolo_b:
                    st.markdown(
                        img_data_uri_html(live_yolo_b, height_px=265, alt="CCTV YOLO"),
                        unsafe_allow_html=True,
                    )
                    if st.button(
                        "Ampliar detección YOLO en HD",
                        key=f"zoom_right_only_{inc_id}_{override_cam_id or 'auto'}",
                        width="stretch",
                    ):
                        open_hd_photo_dialog(
                            headline=hd_headline,
                            subtitle=hd_subtitle,
                            frames=hd_frames,
                            initial_index=_zoom_idx(live_yolo_b),
                        )

            st.markdown(
                f"""
                <div class="telemetry-grid">
                  <div class="telemetry-cell">
                    <div class="telemetry-lbl">Vehículos ahora</div>
                    <div class="telemetry-val">{int(live_yolo.get("vehicle_count") or 0)}</div>
                  </div>
                  <div class="telemetry-cell">
                    <div class="telemetry-lbl">Coches</div>
                    <div class="telemetry-val">{int(live_yolo.get("cars") or 0)}</div>
                  </div>
                  <div class="telemetry-cell">
                    <div class="telemetry-lbl">Pesados</div>
                    <div class="telemetry-val">{int(live_yolo.get("heavy_vehicles") or 0)}</div>
                  </div>
                  <div class="telemetry-cell">
                    <div class="telemetry-lbl">Condición visual</div>
                    <div class="telemetry-val" style="font-size:0.78rem;font-family:Inter;">
                      {html.escape(str(live_labels.get("luz") or "-"))} ·
                      {html.escape(str(live_labels.get("visibilidad") or "-"))}
                    </div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif not ok_cam:
            st.warning("Servicio de visión YOLO (:8001) no disponible en este instante.")


def render_live_traffic(model_info: dict[str, Any]) -> None:
    """Render Task-first Control Center prioritized around accidents and CCTV evidence."""
    _ = model_info
    df, err = fetch_and_score_live_incidences(max_pages=35)
    if err:
        st.error(err)
        return
    if df.empty:
        st.info("Open Data Euskadi no devolvió incidencias activas en este instante.")
        return

    # Resolve bridge states BEFORE instantiating any segmented control / selectbox
    focus_id = st.session_state.pop("focus_incidence_id", None)
    if focus_id:
        match_focus = df[df["incidence_id"].astype(str) == str(focus_id)]
        if not match_focus.empty:
            f_row = match_focus.iloc[0]
            st.session_state["pending_inc_selector"] = str(f_row["inc_key"])
            st.session_state["selected_cam_override"] = None
            st.session_state["cc_prov"] = "Todas"
            if f_row["Tipo"] in UNPLANNED_INCIDENCE_TYPES:
                st.session_state["cc_scope"] = "Imprevistos"
            elif f_row["Tipo"] in WORK_AND_CONGESTION_TYPES:
                st.session_state["cc_scope"] = "Obras y otros"
            elif bool(f_row.get("has_camera")):
                st.session_state["cc_scope"] = "Todos con cámara"
            else:
                st.session_state["cc_scope"] = "Con riesgo"

    if st.session_state.get("cc_scope") not in SCOPE_CHOICES:
        st.session_state["cc_scope"] = "Imprevistos"
    if st.session_state.get("cc_prov") not in PROV_CHOICES:
        st.session_state["cc_prov"] = "Todas"

    active_prov = st.session_state.get("cc_prov", "Todas")
    prov_pool = df if active_prov == "Todas" else df[df["Provincia"] == active_prov]
    in_domain_pool = prov_pool[~prov_pool["Tipo"].isin(ROUTINE_OOD_TYPES)]
    counts_map = {
        "Imprevistos": int(prov_pool["Tipo"].isin(UNPLANNED_INCIDENCE_TYPES).sum()),
        "Accidentes": int((prov_pool["Tipo"] == "Accidente").sum()),
        "Obras y otros": int(prov_pool["Tipo"].isin(WORK_AND_CONGESTION_TYPES).sum()),
        "Todos con cámara": int(in_domain_pool["has_camera"].sum()),
        "Con riesgo": int(in_domain_pool["Prediccion"].isin(["MEDIA", "ALTA"]).sum()),
    }

    # Row 1: Clean 1-click Filter Bar
    f_quick, f_prov, f_btn = st.columns([2.8, 1.25, 0.52], vertical_alignment="center")
    chosen_scope = f_quick.segmented_control(
        "Filtro operativo",
        SCOPE_CHOICES,
        selection_mode="single",
        required=True,
        key="cc_scope",
        format_func=lambda s: f"{s} ({counts_map.get(s, 0)})",
        label_visibility="collapsed",
        width="stretch",
    )
    sel_scope = chosen_scope or "Imprevistos"

    chosen_prov = f_prov.segmented_control(
        "Territorio",
        PROV_CHOICES,
        selection_mode="single",
        required=True,
        key="cc_prov",
        format_func=lambda p: PROV_LABELS.get(p, p),
        label_visibility="collapsed",
        width="stretch",
    )
    sel_prov = chosen_prov or "Todas"

    if f_btn.button("Actualizar", width="stretch"):
        fetch_and_score_live_incidences.clear()
        fetch_active_cameras.clear()
        fetch_nearest_camera_analysis.clear()
        fetch_camera_analysis_by_id.clear()
        fetch_incidence_explanation.clear()
        fetch_live_datex2_records.clear()
        st.rerun()

    filtered = df.copy()
    if sel_prov != "Todas":
        filtered = filtered[filtered["Provincia"] == sel_prov]
    if sel_scope == "Imprevistos":
        filtered = filtered[filtered["Tipo"].isin(UNPLANNED_INCIDENCE_TYPES)]
    elif sel_scope == "Accidentes":
        filtered = filtered[filtered["Tipo"] == "Accidente"]
    elif sel_scope == "Obras y otros":
        filtered = filtered[filtered["Tipo"].isin(WORK_AND_CONGESTION_TYPES)]
    elif sel_scope == "Todos con cámara":
        filtered = filtered[~filtered["Tipo"].isin(ROUTINE_OOD_TYPES) & filtered["has_camera"]]
    else:
        filtered = filtered[
            ~filtered["Tipo"].isin(ROUTINE_OOD_TYPES)
            & filtered["Prediccion"].isin(["MEDIA", "ALTA"])
        ]
    filtered = filtered.reset_index(drop=True)

    cams_df = fetch_active_cameras()
    if not cams_df.empty and sel_prov != "Todas":
        cams_df = cams_df[cams_df["province"] == sel_prov].reset_index(drop=True)

    if filtered.empty and cams_df.empty:
        st.info("No hay incidencias ni cámaras para el filtro actual.")
        return

    geo = filtered.dropna(subset=["lat", "lon"]).reset_index(drop=True)
    inspect_df = filtered if not filtered.empty else pd.DataFrame()
    keys_list = inspect_df["inc_key"].tolist() if not inspect_df.empty else []

    pending_inc = st.session_state.pop("pending_inc_selector", None)
    if pending_inc and pending_inc in keys_list:
        st.session_state["inc_selector"] = pending_inc
    elif keys_list and st.session_state.get("inc_selector") not in keys_list:
        st.session_state["inc_selector"] = keys_list[0]

    # Row 2: Quick-pick Strip of Captured Accidents & Camera Incidents (up to 4 cards)
    cam_cards_df = (
        filtered[filtered["has_t0"] | filtered["has_camera"]].head(4)
        if not filtered.empty
        else pd.DataFrame()
    )
    active_key = st.session_state.get("inc_selector")
    if not cam_cards_df.empty:
        st.markdown(
            '<div style="font-size:0.78rem;font-weight:700;color:#475569;'
            'text-transform:uppercase;letter-spacing:0.05em;margin:0.15rem 0 0.35rem 0;">'
            "Sucesos captados en cámara (selección rápida de 1 clic)</div>",
            unsafe_allow_html=True,
        )
        card_cols = st.columns(4, gap="small")
        for idx, (_, c_row) in enumerate(cam_cards_df.iterrows()):
            with card_cols[idx]:
                with st.container(border=True):
                    c_key = str(c_row["inc_key"])
                    is_active = c_key == active_key
                    badge_cls = (
                        "capture-badge-acc"
                        if c_row["Tipo"] == "Accidente"
                        else "capture-badge-other"
                    )
                    cam_name = str(c_row.get("t0_cam_name") or c_row.get("nearest_cam_name") or "-")
                    dist_km = c_row.get("t0_dist_km")
                    dist_txt = f"a {dist_km} km" if dist_km is not None else ""

                    thumb_uri = c_row.get("t0_annotated_uri") or c_row.get("t0_original_uri")
                    thumb_bytes = download_s3_image_bytes(thumb_uri) if thumb_uri else None
                    if thumb_bytes:
                        st.markdown(
                            img_data_uri_html(thumb_bytes, height_px=88, alt=cam_name),
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f'<div class="capture-thumb">Cámara cercana en directo<br>'
                            f"{html.escape(cam_name)} ({html.escape(dist_txt)})</div>",
                            unsafe_allow_html=True,
                        )

                    veh_n = int(c_row.get("t0_vehicles") or 0)
                    meta_line = (
                        f"{cam_name} · {dist_txt}"
                        if not bool(c_row.get("has_t0"))
                        else f"t0: {cam_name} · {veh_n} veh."
                    )
                    c_pred = str(c_row.get("Prediccion") or "-")
                    c_conf = float(c_row.get("Confianza (%)") or 0.0)
                    c_color = SEVERITY_COLORS.get(c_pred, "#475569")
                    st.markdown(
                        f"""
                        <div class="capture-card" style="margin-top:0.35rem;">
                          <div style="display:flex;justify-content:space-between;
                                      align-items:center;gap:0.3rem;flex-wrap:wrap;">
                            <div style="display:flex;align-items:center;gap:0.28rem;">
                              <span class="{badge_cls}">{html.escape(str(c_row["Tipo"]))}</span>
                              <span style="font-size:0.64rem;font-weight:700;
                                           padding:0.06rem 0.35rem;border-radius:4px;
                                           background:{c_color}14;color:{c_color};
                                           border:1px solid {c_color}44;">
                                {html.escape(c_pred)} {c_conf:.0f}%
                              </span>
                            </div>
                            <span style="font-family:'JetBrains Mono',monospace;font-size:0.75rem;
                                         font-weight:700;color:#0f172a;">
                              {html.escape(str(c_row["Carretera"]))}
                            </span>
                          </div>
                          <div style="font-size:0.74rem;color:#475569;margin-top:0.2rem;
                                      white-space:nowrap;overflow:hidden;text-overflow:ellipsis;"
                               title="{html.escape(meta_line)}">
                            {html.escape(meta_line)}
                          </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    btn_lbl = "En pantalla" if is_active else "Ver en cámara"
                    if st.button(
                        btn_lbl,
                        key=f"quick_card_{idx}_{c_key}",
                        type="primary" if is_active else "secondary",
                        disabled=is_active,
                        width="stretch",
                    ):
                        st.session_state["pending_inc_selector"] = c_key
                        st.session_state["selected_cam_override"] = None
                        st.rerun()

    # Row 3: Main Split Stage (Left = Focused Map + Prediction XAI | Right = CCTV Evidence Photos)
    col_left, col_right = st.columns([0.92, 1.42], gap="medium")

    sel_row: pd.Series | None = None
    with col_left:
        with st.container(border=True):
            if inspect_df.empty:
                st.info("No hay incidencias activas con este filtro.")
            else:
                labels_by_key = {
                    str(r["inc_key"]): _select_label(r) for _, r in inspect_df.iterrows()
                }
                head_col, focus_col = st.columns([1.45, 1.0], vertical_alignment="center")
                head_col.markdown(
                    '<div class="bento-head">Suceso y ubicación</div>',
                    unsafe_allow_html=True,
                )
                focus_map = focus_col.toggle("Enfocar aviso", value=True, key="cc_focus_map")

                selected_key = st.selectbox(
                    "Suceso seleccionado",
                    options=keys_list,
                    key="inc_selector",
                    format_func=lambda k: labels_by_key.get(k, k),
                    label_visibility="collapsed",
                )
                sel_row = inspect_df[inspect_df["inc_key"] == selected_key].iloc[0]

                fig_map = _build_focused_map(
                    geo,
                    cams_df,
                    sel_row=sel_row,
                    focus_selected=focus_map,
                )
                map_event = st.plotly_chart(
                    fig_map,
                    key="live_inc_map",
                    on_select="rerun",
                    selection_mode="points",
                    width="stretch",
                )
                clicked_token = _extract_clicked_token(map_event)
                if clicked_token is None:
                    st.session_state["last_map_token"] = None
                elif clicked_token != st.session_state.get("last_map_token"):
                    st.session_state["last_map_token"] = clicked_token
                    if clicked_token.startswith("inc:"):
                        inc_k = clicked_token.split("inc:", 1)[1]
                        if inc_k in set(keys_list):
                            st.session_state["pending_inc_selector"] = inc_k
                            st.session_state["selected_cam_override"] = None
                            st.rerun()
                    elif clicked_token.startswith("cam:"):
                        cam_id = clicked_token.split("cam:", 1)[1]
                        st.session_state["selected_cam_override"] = cam_id
                        st.rerun()

                # Compact IA Severity + XAI Tornado + Context inside Left Card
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
                    conf_line = "Excluido del scoring ML (boletín rutinario)"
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
                    conf_line = f"Confianza IA: <strong>{conf_pct:.1f}%</strong>"

                dtgv_html = (
                    f'<div class="info-callout" style="margin-top:0.42rem;">'
                    f"<strong>DT-GV (DATEX II):</strong> {html.escape(dx_txt)}</div>"
                    if dx_txt
                    else ""
                )
                osm_fallback_html = (
                    f'<div class="info-callout" style="margin-top:0.42rem;">'
                    f"<strong>Geometría vía (OSM):</strong> {html.escape(osm_txt)}</div>"
                    if osm_txt and not ctx_html
                    else ""
                )

                st.markdown(
                    f"""
                    <div style="border-top:1px solid #e2e8f0;padding-top:0.48rem;
                                margin-top:0.2rem;">
                      <div style="display:flex;justify-content:space-between;align-items:center;
                                  gap:0.45rem;flex-wrap:wrap;">
                        <div>
                          <span style="font-size:0.98rem;font-weight:700;color:#0f172a;">
                            {html.escape(str(sel_row["Carretera"]))}
                          </span>
                          <span style="color:#64748b;font-size:0.79rem;">
                            · {html.escape(str(sel_row["Provincia"]))} ·
                            {html.escape(str(sel_row["Municipio"]))}
                          </span>
                        </div>
                        <div>{severity_badge_html(pred_sev)}</div>
                      </div>
                      <div style="color:#475569;font-size:0.78rem;margin-top:0.25rem;
                                  line-height:1.42;">
                        <strong>{html.escape(str(sel_row["Tipo"]))}</strong>
                        ({html.escape(str(sel_row["Causa"]))}) ·
                        Sentido: {html.escape(str(sel_row["Sentido"]))}<br>
                        Oficial: <strong>{html.escape(str(sel_row["Nivel oficial"]))}</strong> ·
                        {conf_line}
                      </div>
                      {bars_html}
                      {xai_html}
                      {ctx_html}
                      {dtgv_html}
                      {osm_fallback_html}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with col_right:
        if sel_row is not None:
            _render_evidence_panel(sel_row)
        elif st.session_state.get("selected_cam_override"):
            _render_evidence_panel(pd.Series({"lat": None, "lon": None}))

    # Row 4: Interactive Prioritized Table (Evidencia CCTV first!)
    with st.container(border=True):
        st.markdown(
            '<div class="bento-head">Listado de incidencias priorizadas (clica una fila '
            "para ver su cámara)</div>",
            unsafe_allow_html=True,
        )
        cols = [
            "Evidencia CCTV",
            "Tipo",
            "Carretera",
            "Municipio",
            "Provincia",
            "Causa",
            "Fecha",
            "Nivel oficial",
            "Prediccion",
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

    with st.expander("Historial de capturas automáticas t0 y alertas Telegram", expanded=False):
        recent_snaps = load_recent_snapshots(limit=12)
        if recent_snaps.empty:
            st.info(
                "Sin capturas t0 registradas todavía. DAG `04_capture_live_snapshots` cada 10m."
            )
        else:
            st.dataframe(recent_snaps, width="stretch", hide_index=True)

    st.caption(
        "Atribución de datos: © OpenStreetMap contributors (ODbL) · "
        "Open Data Euskadi / Trafikoa · NAP DGT (DT-GV DATEX II v1.0)."
    )
