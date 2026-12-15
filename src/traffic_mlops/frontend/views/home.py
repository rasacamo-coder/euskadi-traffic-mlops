"""View 0: Friendly Overview with real t0 accident gallery, live KPIs & MLOps guide."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import streamlit as st

from traffic_mlops.frontend.api_client import (
    download_s3_image_bytes,
    load_monitoring_snapshot,
    load_valid_snapshots_map,
    score_snapshot_cards,
)
from traffic_mlops.frontend.styles import (
    SEVERITY_COLORS,
    hero_banner_html,
    img_data_uri_html,
    kpi_card_html,
    open_hd_photo_dialog,
)


def _format_madrid_ts(raw_ts: Any) -> str:
    if raw_ts is None:
        return "-"
    ts = pd.to_datetime(raw_ts, errors="coerce", utc=True)
    if pd.isna(ts):
        return str(raw_ts)[:16].replace("T", " ")
    return ts.tz_convert("Europe/Madrid").strftime("%d/%m %H:%M")


def render_home(
    model_info: dict[str, Any],
    vision_health: dict[str, Any] | None = None,
) -> None:
    """Render overview without duplicate navigation buttons, showcasing captured t0 accidents."""
    st.markdown(
        hero_banner_html(
            eyebrow="OPEN DATA EUSKADI · CENTRO DE INTELIGENCIA VIAL",
            title="Detección temprana y verificación en cámara de incidentes en carretera",
            lead=(
                "Supervisa en tiempo real los avisos de tráfico de Euskadi, estima su severidad "
                "combinando clima horario y geometría OpenStreetMap, archiva la foto inicial (t0) "
                "de cada nuevo accidente con YOLOv8n y audita la salud del modelo en Grafana y "
                "Evidently."
            ),
        ),
        unsafe_allow_html=True,
    )

    model_ver = model_info.get("model_version") or "-"
    feat_ver = model_info.get("feature_set_version") or "v3_weather_osm"
    cv_f1 = (model_info.get("metrics") or {}).get("cv_f1_macro_mean")
    cv_txt = (
        f"{feat_ver} · CV F1 {cv_f1:.3f}" if isinstance(cv_f1, float) else f"{feat_ver} · @champion"
    )

    vh = vision_health or {}
    cams_n = int(vh.get("active_cameras") or vh.get("cameras_cached") or 0)

    counts_map: dict[str, int] = {}
    snap: dict[str, Any] = {}
    try:
        snap = load_monitoring_snapshot()
        counts_df = snap.get("counts")
        if counts_df is not None and not counts_df.empty:
            counts_map = {str(r["tabla"]): int(r["filas"]) for _, r in counts_df.iterrows()}
    except Exception:
        counts_map = {}
        snap = {}

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        kpi_card_html("Modelo activo", f"@champion v{model_ver}", cv_txt),
        unsafe_allow_html=True,
    )
    k2.markdown(
        kpi_card_html(
            "Cámaras CCTV activas",
            str(cams_n) if cams_n else "En línea",
            "Red pública Trafikoa + YOLOv8n",
        ),
        unsafe_allow_html=True,
    )
    k3.markdown(
        kpi_card_html(
            "Red vial OpenStreetMap",
            f"{counts_map.get('dw.osm_road_segments', 0):,}".replace(",", "."),
            "Tramos País Vasco (carriles / km/h)",
        ),
        unsafe_allow_html=True,
    )
    k4.markdown(
        kpi_card_html(
            "Incidencias en almacén",
            f"{counts_map.get('dw.traffic_incidences', 0):,}".replace(",", "."),
            f"{counts_map.get('dw.incidence_snapshots', 0)} capturas t0 archivadas",
        ),
        unsafe_allow_html=True,
    )

    # Protagonist section: Real captured t0 accident/unplanned gallery
    snaps_map = load_valid_snapshots_map()
    if snaps_map:
        sorted_snaps = sorted(
            snaps_map.values(),
            key=lambda s: (
                1 if str(s.get("incidence_type")) == "Accidente" else 0,
                1 if int(s.get("vehicle_count") or 0) > 0 else 0,
                str(s.get("captured_at") or ""),
            ),
            reverse=True,
        )[:3]

        snap_preds = score_snapshot_cards(
            tuple(str(s.get("incidence_id") or "") for s in sorted_snaps)
        )
        st.markdown("#### Últimos accidentes e imprevistos captados en cámara (t0)")
        st.caption(
            "El sistema fotografía automáticamente la cámara más cercana en el instante de alta "
            "del aviso para contrastar el triaje ML con la afectación real en calzada."
        )
        g_cols = st.columns(len(sorted_snaps), gap="medium")
        for col, item in zip(g_cols, sorted_snaps, strict=False):
            with col:
                with st.container(border=True):
                    inc_id = str(item.get("incidence_id") or "")
                    inc_type = str(item.get("incidence_type") or "Imprevisto")
                    badge_cls = (
                        "capture-badge-acc" if inc_type == "Accidente" else "capture-badge-other"
                    )
                    road = html.escape(str(item.get("road") or "-"))
                    prov = html.escape(str(item.get("province") or "-"))
                    cam = html.escape(str(item.get("camera_name") or item.get("camera_id") or "-"))
                    dist = item.get("distance_km")
                    veh = int(item.get("vehicle_count") or 0)
                    ts_txt = _format_madrid_ts(item.get("captured_at"))

                    ann_bytes = download_s3_image_bytes(item.get("annotated_s3_uri"))
                    orig_bytes = download_s3_image_bytes(item.get("original_s3_uri"))
                    img_bytes = ann_bytes or orig_bytes
                    if img_bytes:
                        st.markdown(
                            img_data_uri_html(img_bytes, height_px=175, alt=f"{road} {cam}"),
                            unsafe_allow_html=True,
                        )

                    pred_info = snap_preds.get(inc_id) or {}
                    pred_sev = str(pred_info.get("predicted_severity") or "")
                    conf_pct = pred_info.get("confidence_pct")
                    ml_badge_html = ""
                    if pred_sev:
                        ml_color = SEVERITY_COLORS.get(pred_sev, "#475569")
                        conf_s = f" {conf_pct:.0f}%" if conf_pct is not None else ""
                        ml_badge_html = (
                            f'<span style="font-size:0.66rem;font-weight:700;'
                            f"padding:0.08rem 0.42rem;border-radius:5px;"
                            f"background:{ml_color}14;color:{ml_color};"
                            f'border:1px solid {ml_color}44;">'
                            f"IA: {html.escape(pred_sev)}{html.escape(conf_s)}</span>"
                        )

                    dist_txt = f"a {dist} km" if dist is not None else ""
                    st.markdown(
                        f"""
                        <div style="margin-top:0.5rem;">
                          <div style="display:flex;justify-content:space-between;align-items:center;
                                      gap:0.35rem;flex-wrap:wrap;">
                            <div style="display:flex;align-items:center;gap:0.3rem;flex-wrap:wrap;">
                              <span class="{badge_cls}">{html.escape(inc_type)}</span>
                              {ml_badge_html}
                            </div>
                            <span style="font-size:0.74rem;color:#64748b;">
                              {html.escape(ts_txt)}
                            </span>
                          </div>
                          <div style="font-weight:700;color:#0f172a;font-size:0.95rem;
                                      margin-top:0.28rem;">
                            {road} · {prov}
                          </div>
                          <div style="font-size:0.79rem;color:#475569;margin-top:0.12rem;">
                            Cámara: <strong>{cam}</strong> {html.escape(dist_txt)} ·
                            <strong>{veh}</strong> veh. YOLO
                          </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    b_zoom, b_ctrl = st.columns([0.92, 1.28], gap="small")
                    if b_zoom.button(
                        "Ampliar HD",
                        key=f"home_zoom_{inc_id}",
                        disabled=img_bytes is None,
                        width="stretch",
                    ):
                        hd_frames: list[tuple[str, bytes, str]] = []
                        if ann_bytes:
                            cam_name_hd = item.get("camera_name") or cam
                            hd_frames.append(
                                (
                                    "Captura t0 · YOLOv8n",
                                    ann_bytes,
                                    f"t0 ({ts_txt}) · {cam_name_hd} · {veh} veh.",
                                )
                            )
                        if orig_bytes:
                            hd_frames.append(
                                (
                                    "Captura t0 · Original",
                                    orig_bytes,
                                    f"Imagen original CCTV sin etiquetas ({ts_txt})",
                                )
                            )
                        open_hd_photo_dialog(
                            headline=(
                                f"{item.get('incidence_type')} · {item.get('road')} "
                                f"({item.get('province')})"
                            ),
                            subtitle=(
                                f"Cámara {item.get('camera_name') or '-'} {dist_txt} · "
                                f"Vehículos en t0: {veh}"
                            ),
                            frames=hd_frames,
                        )
                    if b_ctrl.button(
                        "Abrir en Control",
                        key=f"home_inspect_{inc_id}",
                        type="primary",
                        width="stretch",
                    ):
                        st.session_state["focus_incidence_id"] = inc_id
                        st.session_state["nav_page"] = "Centro de Control"
                        st.rerun()

    st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)
    c_left, c_right = st.columns([1.15, 1], gap="medium")
    with c_left:
        st.markdown("#### Cómo funciona la plataforma en 4 pasos")
        r1c1, r1c2 = st.columns(2)
        r2c1, r2c2 = st.columns(2)
        steps = [
            (
                r1c1,
                "01",
                "Ingesta y clima horario",
                "Airflow recoge avisos de Open Data Euskadi, cruza lluvia/viento de Open-Meteo y "
                "captura la foto t0 con alerta en Telegram.",
            ),
            (
                r1c2,
                "02",
                "Entrenamiento validado",
                "Ventana de 45 días con Walk-Forward CV, 30 variables (clima + OSM) y promoción "
                "automática sin fuga en MLflow.",
            ),
            (
                r2c1,
                "03",
                "Triaje XAI y visión YOLO",
                "FastAPI predice severidad y explica por qué; Vision API contrasta la incidencia "
                "con la cámara pública más cercana.",
            ),
            (
                r2c2,
                "04",
                "Observabilidad continua",
                "Evidently detecta cambios de distribución (clima, carreteras y predicciones) y "
                "Grafana muestra métricas en vivo.",
            ),
        ]
        for target_col, step_num, title, desc in steps:
            target_col.markdown(
                f"""
                <div class="section-card" style="min-height:132px;">
                  <div class="section-step">PASO {step_num}</div>
                  <div class="section-title">{title}</div>
                  <p style="margin:0;color:#475569;font-size:0.8rem;line-height:1.42;">{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with c_right:
        st.markdown("#### Qué significan los niveles de severidad")
        st.markdown(
            """
            | Nivel | Etiqueta oficial (`incidenceLevel`) | Significado en carretera |
            | :--- | :--- | :--- |
            | **BAJA** | Blanco / Verde / Abierto | Circulación fluida sin retenciones |
            | **MEDIA** | Amarillo / Precaución | Circulación condicionada o retención parcial |
            | **ALTA** | Rojo / Negro / Cerrado | Retención grave, desvío o corte total |
            """
        )
        drift_df = snap.get("drift")
        if drift_df is not None and not drift_df.empty:
            latest_d = drift_df.iloc[0]
            d_flag = "Drift activo" if bool(latest_d.get("drift")) else "Sin Drift"
            d_cols = str(latest_d.get("columnas") or "-")
            d_jsd = latest_d.get("drift_pred")
            drift_summary = f"{d_flag} · {d_cols} vars · JSD pred. {d_jsd}"
        else:
            drift_summary = "Pendiente de evaluación"

        avg_lat = float(snap.get("avg_latency_ms") or 0.0)
        algo = html.escape(str(model_info.get("algorithm") or "random_forest"))
        pred_logs = int(counts_map.get("monitoring.prediction_logs", 0))
        pred_logs_str = f"{pred_logs:,}".replace(",", ".")

        st.markdown(
            f"""
            <div class="section-card" style="margin-top:0.55rem;">
              <div class="section-title" style="margin-bottom:0.25rem;">
                Salud del ciclo MLOps y tesis multimodal
              </div>
              <p style="margin:0;color:#475569;font-size:0.79rem;line-height:1.45;">
                Al registrarse un aviso (<strong>t0</strong>) aún no existe etiqueta oficial:
                el modelo tabular estima la severidad y explica sus factores
                (<strong>XAI</strong>), mientras <strong>YOLOv8n</strong> contrasta la afectación
                física en la cámara pública.
              </p>
              <div class="mlops-thesis-grid">
                <div class="mlops-thesis-item">
                  <strong>@champion v{html.escape(str(model_ver))}</strong> ({algo})<br>
                  <span style="color:#64748b;">{html.escape(cv_txt)}</span>
                </div>
                <div class="mlops-thesis-item">
                  <strong>Evidently &amp; FastAPI</strong><br>
                  <span style="color:#64748b;">
                    {html.escape(drift_summary)} · {pred_logs_str} logs ({avg_lat:.1f} ms)
                  </span>
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
