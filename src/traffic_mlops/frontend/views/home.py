"""View 0: Home overview, architecture flow, KPIs, and severity/confidence guide."""

from __future__ import annotations

from typing import Any

import streamlit as st

from traffic_mlops.frontend.api_client import load_monitoring_snapshot
from traffic_mlops.frontend.styles import kpi_card_html


def render_home(model_info: dict[str, Any]) -> None:
    """Render the platform overview, live stack counters, architecture steps, and guide."""
    st.markdown(
        """
        <div class="section-card">
          <div class="section-title">Que hace esta plataforma</div>
          <p style="margin:0;color:#334155;font-size:0.93rem;line-height:1.55;">
            <strong>Euskadi Traffic MLOps</strong> monitoriza en tiempo real las incidencias
            publicadas por <strong>Open Data Euskadi</strong>, las enriquece con clima horario
            provincial (<strong>Open-Meteo</strong>) y predice su severidad en carretera
            (<strong>BAJA</strong>, <strong>MEDIA</strong> o <strong>ALTA</strong>) con un modelo
            versionado en MLflow. Al clicar una incidencia en el mapa, el servicio de vision
            (<strong>YOLOv8n</strong>) consulta bajo demanda la camara publica mas cercana para
            comprobar el estado real de la via sin alterar el modelo tabular.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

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
            "Historico Open Data Euskadi",
        ),
        unsafe_allow_html=True,
    )
    k3.markdown(
        kpi_card_html(
            "Observaciones meteorologicas",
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

    st.markdown("#### Flujo de trabajo MLOps")
    s1, s2, s3, s4 = st.columns(4)
    steps = [
        (
            "1. Ingesta diaria",
            "Airflow descarga avisos de Open Data Euskadi, guarda JSON crudo en MinIO e ingiere "
            "clima horario en PostgreSQL.",
        ),
        (
            "2. Entrenamiento y Quality Gate",
            "Ventana deslizante de 45 dias con Walk-Forward CV y regla anti-fuga para promocionar "
            "el @champion en MLflow.",
        ),
        (
            "3. Serving e inspeccion visual",
            "FastAPI (:8000) predice severidad y la API de vision (:8001) analiza con YOLOv8n "
            "la camara mas cercana bajo demanda.",
        ),
        (
            "4. Monitorizacion de drift",
            "Evidently compara distribuciones respecto al entrenamiento y publica alertas, "
            "reportes HTML y metricas en Grafana.",
        ),
    ]
    for col, (title, desc) in zip((s1, s2, s3, s4), steps, strict=False):
        col.markdown(
            f"""
            <div class="section-card" style="min-height:142px;">
              <div class="section-title">{title}</div>
              <p style="margin:0;color:#475569;font-size:0.84rem;line-height:1.45;">{desc}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    c_left, c_right = st.columns([1.2, 1])
    with c_left:
        st.markdown("#### Criterio oficial de severidad (Trafikoa / DGT)")
        st.markdown(
            """
            | Nivel | Etiqueta oficial (`incidenceLevel`) | Significado operativo |
            | :--- | :--- | :--- |
            | **BAJA** | Blanco / Verde / Abierto | Circulacion fluida sin retenciones |
            | **MEDIA** | Amarillo / Precaucion | Circulacion condicionada o retencion |
            | **ALTA** | Rojo / Negro / Cerrado | Retencion grave o corte total |
            """
        )

    with c_right:
        st.markdown("#### Que significa el porcentaje de confianza")
        st.markdown(
            """
            <div class="info-callout">
              Aunque todas las predicciones salen del mismo modelo <strong>@champion</strong>, cada
              incidencia obtiene una probabilidad distinta para <strong>BAJA</strong>,
              <strong>MEDIA</strong> y <strong>ALTA</strong> (suman 100 %).<br><br>
              La confianza es la probabilidad de la clase ganadora en ese caso concreto: un
              <strong>90 %</strong> indica un patron muy claro en el historico; un
              <strong>48 %</strong> indica un aviso ambiguo entre dos niveles donde conviene
              revisar la camara mas cercana en el mapa.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    b1, b2, _ = st.columns([1.1, 1.1, 2.5])
    if b1.button("Ir a Mapa en vivo", type="primary", width="stretch"):
        st.session_state["nav_page"] = "Mapa en vivo"
        st.rerun()
    if b2.button("Abrir Simulador", width="stretch"):
        st.session_state["nav_page"] = "Simulador"
        st.rerun()
