"""View 0: Signature Hero banner, monospace KPIs, workflow overview, and XAI/severity guide."""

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
                "meteorología horaria de Open-Meteo, explicación local de factores clave (XAI) "
                "y verificación visual bajo demanda con YOLOv8n sobre cámaras CCTV públicas."
            ),
        ),
        unsafe_allow_html=True,
    )

    cta1, cta2, cta3, _ = st.columns([1.05, 1.05, 1.25, 1.65])
    if cta1.button("Abrir Mapa en vivo", type="primary", width="stretch"):
        st.session_state["nav_page"] = "Mapa en vivo"
        st.rerun()
    if cta2.button("Probar Simulador", width="stretch"):
        st.session_state["nav_page"] = "Simulador"
        st.rerun()
    if cta3.button("Monitorización MLOps", width="stretch"):
        st.session_state["nav_page"] = "Monitorización MLOps"
        st.rerun()

    st.markdown("<div style='height:0.55rem'></div>", unsafe_allow_html=True)

    # Live KPI cards from MLflow metadata & PostgreSQL Data Warehouse
    model_ver = model_info.get("model_version") or "-"
    cv_f1 = (model_info.get("metrics") or {}).get("cv_f1_macro_mean")
    cv_txt = f"CV F1 {cv_f1:.3f}" if isinstance(cv_f1, float) else "MLflow @champion"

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
            "Observaciones meteorológicas",
            f"{counts_map.get('dw.weather_observations', 0):,}".replace(",", "."),
            "Open-Meteo horario (3 provincias)",
        ),
        unsafe_allow_html=True,
    )
    k4.markdown(
        kpi_card_html(
            "Predicciones registradas",
            f"{counts_map.get('monitoring.prediction_logs', 0):,}".replace(",", "."),
            "Logs de inferencia FastAPI",
        ),
        unsafe_allow_html=True,
    )

    st.markdown("#### Arquitectura operativa MLOps")
    s1, s2, s3, s4 = st.columns(4)
    steps = [
        (
            "01",
            "Ingesta y clima horario",
            "Airflow descarga avisos de Open Data Euskadi, archiva JSON crudo en MinIO y cruza "
            "temperatura, lluvia y viento de Open-Meteo en PostgreSQL.",
        ),
        (
            "02",
            "Entrenamiento y Quality Gate",
            "Ventana deslizante de 45 días con Walk-Forward CV, regla anti-fuga de clases y "
            "promoción automática del @champion en MLflow.",
        ),
        (
            "03",
            "Serving XAI y visión CCTV",
            "FastAPI (:8000) devuelve severidad, probabilidades y factores XAI; Vision API "
            "(:8001) inspecciona con YOLOv8n la cámara más cercana.",
        ),
        (
            "04",
            "Monitorización y Drift",
            "Evidently evalúa deriva de covariables y predicciones (JSD), guarda reportes HTML "
            "en MinIO y alimenta tableros en Grafana.",
        ),
    ]
    for col, (step_num, title, desc) in zip((s1, s2, s3, s4), steps, strict=False):
        col.markdown(
            f"""
            <div class="section-card" style="min-height:165px;">
              <div class="section-step">PASO {step_num}</div>
              <div class="section-title">{title}</div>
              <p style="margin:0;color:#475569;font-size:0.84rem;line-height:1.48;">{desc}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    c_left, c_right = st.columns([1.15, 1])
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
        st.markdown("#### Confianza y factores clave (XAI)")
        st.markdown(
            """
            <div class="info-callout">
              Cada aviso recibe una distribución de probabilidad entre <strong>BAJA</strong>,
              <strong>MEDIA</strong> y <strong>ALTA</strong> junto a los 4 factores locales (XAI)
              que más explican el resultado mediante oclusión por grupos de variables.<br><br>
              Un <strong>90 %</strong> indica un patrón histórico inequívoco; valores cercanos al
              <strong>50 %</strong> señalan avisos ambiguos donde merece la pena contrastar con la
              cámara CCTV más próxima en el mapa.
            </div>
            """,
            unsafe_allow_html=True,
        )
