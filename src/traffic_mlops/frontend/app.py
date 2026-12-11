"""Streamlit entrypoint for Euskadi Traffic Control Room & MLOps Platform."""

from __future__ import annotations

import streamlit as st

from traffic_mlops.frontend.api_client import call_api
from traffic_mlops.frontend.styles import inject_styles
from traffic_mlops.frontend.views.control_center import render_control_center
from traffic_mlops.frontend.views.mlops_health import render_mlops_health
from traffic_mlops.frontend.views.simulator import render_simulator

st.set_page_config(
    page_title="Euskadi Traffic Control Room · MLOps",
    page_icon="🚦",
    layout="wide",
)

inject_styles()

with st.sidebar:
    st.markdown("### 🚦 Euskadi Control Room")
    st.caption("FastAPI (ML + YOLOv8n) · MLflow · Airflow · Evidently · Grafana")

    ok_health, health_data = call_api("/health")
    ok_info, model_info = call_api("/model-info")
    if not ok_info or not isinstance(model_info, dict):
        model_info = {}

    if ok_health and health_data.get("model_loaded"):
        st.success(f"FastAPI OK · Severidad v{health_data.get('model_version')} (@champion)")
    elif ok_health:
        st.warning("FastAPI activo sin modelo @champion.")
    else:
        st.error(f"FastAPI no disponible: {health_data}")

    if model_info.get("congestion_model_loaded"):
        cm = model_info.get("congestion_metrics") or {}
        st.info(
            f"Congestión v{model_info.get('congestion_model_version')} (@champion)  \n"
            f"MAE {cm.get('mae_kmh', 0):.1f} km/h · R² {cm.get('r2', 0):.2f}"
        )

    if st.button("🔄 Recargar modelos @champion", width="stretch"):
        ok_reload, reload_resp = call_api("/reload-model", method="POST")
        if ok_reload:
            st.success(f"Recargado v{reload_resp.get('model_version')}")
            st.rerun()
        else:
            st.error(f"Error al recargar: {reload_resp}")

    st.divider()
    st.markdown("**Herramientas del Stack**")
    st.markdown(
        """
        - [FastAPI Swagger](http://localhost:8000/docs)
        - [MLflow Registry](http://localhost:5000)
        - [Apache Airflow (5 DAGs)](http://localhost:8080)
        - [Grafana Monitor](http://localhost:3000/d/euskadi-traffic-mlops)
        - [MinIO Console](http://localhost:9001)
        """
    )

st.markdown(
    """
    <div class="cc-header">
      <div>
        <h1 class="cc-title">Centro de Control Vial — Euskadi Traffic MLOps</h1>
        <p class="cc-subtitle">
          Incidencias en vivo, detección YOLOv8n y velocidad estimada en un único panel.
        </p>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_control, tab_sim, tab_mlops = st.tabs(
    ["🗺️ Centro de Control", "🎛️ Simulador «Qué pasaría si...»", "📊 MLOps & Drift"]
)

with tab_control:
    render_control_center(model_info)

with tab_sim:
    render_simulator()

with tab_mlops:
    render_mlops_health(model_info)
