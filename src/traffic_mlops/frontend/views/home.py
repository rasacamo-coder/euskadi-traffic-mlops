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
)
from traffic_mlops.frontend.styles import (
    hero_banner_html,
    img_data_uri_html,
    kpi_card_html,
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
    try:
        snap = load_monitoring_snapshot()
        counts_df = snap.get("counts")
        if counts_df is not None and not counts_df.empty:
            counts_map = {str(r["tabla"]): int(r["filas"]) for _, r in counts_df.iterrows()}
    except Exception:
        counts_map = {}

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

        st.markdown("#### Últimos accidentes e imprevistos captados en cámara (t0)")
        st.caption(
            "El sistema fotografía automáticamente la cámara más cercana en el instante de alta "
            "del aviso para comprobar si hay retención o vehículos implicados."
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

                    img_bytes = download_s3_image_bytes(
                        item.get("annotated_s3_uri") or item.get("original_s3_uri")
                    )
                    if img_bytes:
                        st.markdown(
                            img_data_uri_html(img_bytes, height_px=175, alt=f"{road} {cam}"),
                            unsafe_allow_html=True,
                        )

                    dist_txt = f"a {dist} km" if dist is not None else ""
                    st.markdown(
                        f"""
                        <div style="margin-top:0.5rem;">
                          <div style="display:flex;justify-content:space-between;align-items:center;
                                      gap:0.4rem;">
                            <span class="{badge_cls}">{html.escape(inc_type)}</span>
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
                    if st.button(
                        "Ver afectación en Centro de Control",
                        key=f"home_inspect_{inc_id}",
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
        st.markdown(
            """
            <div class="info-callout" style="margin-top:0.5rem;">
              <strong>Cómo leer los factores XAI:</strong> las barras hacia la derecha
              (<strong>refuerza →</strong>) muestran qué variables empujan hacia esa severidad;
              las barras hacia la izquierda (<strong>← modera</strong>) indican factores que
              reducen el riesgo estimado.
            </div>
            """,
            unsafe_allow_html=True,
        )
