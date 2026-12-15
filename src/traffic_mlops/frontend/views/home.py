"""View 0: Executive Summary with hero banner, live Bento KPIs, architecture & severity guide."""

from __future__ import annotations

from typing import Any

import streamlit as st

from traffic_mlops.frontend.api_client import load_monitoring_snapshot
from traffic_mlops.frontend.styles import hero_banner_html, kpi_card_html


def render_home(model_info: dict[str, Any]) -> None:
    """Render the platform overview, live stack counters, architecture steps, and guide."""
    st.markdown(
        hero_banner_html(
            eyebrow="OPEN DATA EUSKADI · TRIAJE MLOPS EN PRODUCCIÓN",
            title="Control predictivo de severidad vial en tiempo real",
            lead=(
                "Scoring automático de avisos de tráfico (BAJA, MEDIA, ALTA) enriquecido con "
                "meteorología horaria de Open-Meteo y geometría vial offline de OpenStreetMap, "
                "explicabilidad local (XAI), captura automática t0, alertas por Telegram y "
                "verificación visual con YOLOv8n sobre cámaras CCTV públicas."
            ),
        ),
        unsafe_allow_html=True,
    )

    cta1, cta2, cta3, _ = st.columns([1.15, 1.15, 1.25, 1.45])
    if cta1.button("Abrir Centro de Control", type="primary", width="stretch"):
        st.session_state["nav_page"] = "Centro de Control"
        st.rerun()
    if cta2.button("Probar Simulador What-If", width="stretch"):
        st.session_state["nav_page"] = "Simulador What-If"
        st.rerun()
    if cta3.button("Observabilidad MLOps", width="stretch"):
        st.session_state["nav_page"] = "Observabilidad MLOps"
        st.rerun()

    st.markdown("<div style='height:0.45rem'></div>", unsafe_allow_html=True)

    model_ver = model_info.get("model_version") or "-"
    feat_ver = model_info.get("feature_set_version") or "mlflow"
    cv_f1 = (model_info.get("metrics") or {}).get("cv_f1_macro_mean")
    cv_txt = (
        f"{feat_ver} · CV F1 {cv_f1:.3f}" if isinstance(cv_f1, float) else f"{feat_ver} · @champion"
    )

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
        kpi_card_html("Modelo @champion", f"v{model_ver}", cv_txt),
        unsafe_allow_html=True,
    )
    k2.markdown(
        kpi_card_html(
            "Incidencias en warehouse",
            f"{counts_map.get('dw.traffic_incidences', 0):,}".replace(",", "."),
            "Histórico Open Data Euskadi",
        ),
        unsafe_allow_html=True,
    )
    k3.markdown(
        kpi_card_html(
            "Tramos viales OSM offline",
            f"{counts_map.get('dw.osm_road_segments', 0):,}".replace(",", "."),
            "Geofabrik País Vasco (carriles/v. max)",
        ),
        unsafe_allow_html=True,
    )
    k4.markdown(
        kpi_card_html(
            "Capturas t0 / Predicciones",
            (
                f"{counts_map.get('dw.incidence_snapshots', 0)} / "
                f"{counts_map.get('monitoring.prediction_logs', 0):,}".replace(",", ".")
            ),
            "Evidencia inicial MinIO + logs FastAPI",
        ),
        unsafe_allow_html=True,
    )

    st.markdown("#### Arquitectura operativa MLOps")
    s1, s2, s3, s4 = st.columns(4)
    steps = [
        (
            "01",
            "Ingesta y contexto vial",
            "Airflow descarga avisos de Open Data Euskadi, archiva JSON en MinIO, cruza clima "
            "horario Open-Meteo, tramos OSM offline y capturas t0 CCTV con alertas Telegram.",
        ),
        (
            "02",
            "Entrenamiento y Quality Gate",
            "Ventana deslizante de 45 días con Walk-Forward CV, regla anti-fuga de clases, "
            "Permutation Importance por grupos y promoción automática del @champion.",
        ),
        (
            "03",
            "Serving XAI y visión CCTV",
            "FastAPI (:8000) resuelve clima horario real, severidad, barras de probabilidad y "
            "factores Tornado XAI; Vision API (:8001) inspecciona cámaras con YOLOv8n.",
        ),
        (
            "04",
            "Monitorización y Drift",
            "Evidently evalúa deriva de covariables (clima + OSM) y predicciones limpias (JSD), "
            "guarda reportes HTML en MinIO y alimenta Grafana.",
        ),
    ]
    for col, (step_num, title, desc) in zip((s1, s2, s3, s4), steps, strict=False):
        col.markdown(
            f"""
            <div class="section-card" style="min-height:172px;">
              <div class="section-step">PASO {step_num}</div>
              <div class="section-title">{title}</div>
              <p style="margin:0;color:#475569;font-size:0.83rem;line-height:1.48;">{desc}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    c_left, c_right = st.columns([1.12, 1])
    with c_left:
        st.markdown("#### Criterio oficial de severidad (Trafikoa / DGT)")
        st.markdown(
            """
            | Nivel | Etiqueta oficial (`incidenceLevel`) | Significado operativo |
            | :--- | :--- | :--- |
            | **BAJA** | Blanco / Verde / Abierto | Circulación fluida sin retenciones relevantes |
            | **MEDIA** | Amarillo / Precaución | Circulación condicionada o retención parcial |
            | **ALTA** | Rojo / Negro / Cerrado | Retención grave, desvío o corte de calzada |
            """
        )

    with c_right:
        st.markdown("#### Explicabilidad local Tornado (XAI)")
        st.markdown(
            """
            <div class="info-callout">
              Cada predicción calcula mediante oclusión coherente por grupos qué variables
              <strong>refuerzan (→)</strong> o <strong>moderan (←)</strong> la clase asignada
              en puntos porcentuales (pp), junto al contexto meteorológico y geométrico OSM
              inyectado en tiempo real.<br><br>
              Los boletines rutinarios de puertos de montaña y vialidad invernal se excluyen del
              scoring automático para evitar predicciones fuera de distribución y deriva espuria.
            </div>
            """,
            unsafe_allow_html=True,
        )
