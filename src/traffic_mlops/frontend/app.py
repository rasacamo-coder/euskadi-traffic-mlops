"""Streamlit entrypoint for Euskadi Traffic MLOps Platform."""

from __future__ import annotations

import streamlit as st

from traffic_mlops.frontend.api_client import call_api
from traffic_mlops.frontend.styles import inject_styles, status_pill_html
from traffic_mlops.frontend.views.live_traffic import render_live_traffic
from traffic_mlops.frontend.views.monitoring import render_monitoring
from traffic_mlops.frontend.views.simulator import render_simulator

st.set_page_config(
    page_title="Euskadi Traffic MLOps",
    layout="wide",
    initial_sidebar_state="collapsed",
)

inject_styles()

ok_health, health_data = call_api("/health")
ok_info, model_info = call_api("/model-info")
if not ok_info or not isinstance(model_info, dict):
    model_info = {}

if ok_health and health_data.get("model_loaded"):
    pill = status_pill_html(
        f"Servicio activo · Modelo v{health_data.get('model_version')} (@champion)",
        ok=True,
    )
elif ok_health:
    pill = status_pill_html("FastAPI activo · Sin modelo @champion", ok=False)
else:
    pill = status_pill_html("FastAPI no disponible", ok=False)

st.markdown(
    f"""
    <div class="topbar">
      <div>
        <h1 class="topbar-title">Euskadi Traffic MLOps</h1>
        <p class="topbar-sub">
          Prediccion en tiempo real de severidad vial enriquecida con clima horario.
        </p>
      </div>
      <div>{pill}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_live, tab_sim, tab_mon = st.tabs(["Trafico en vivo", "Simulador", "Monitorizacion MLOps"])

with tab_live:
    render_live_traffic(model_info)

with tab_sim:
    render_simulator()

with tab_mon:
    render_monitoring(model_info)
