"""Streamlit entrypoint with clean ordered left sidebar for Euskadi Traffic MLOps."""

from __future__ import annotations

import streamlit as st

from traffic_mlops.frontend.api_client import call_api, call_vision_api
from traffic_mlops.frontend.styles import inject_styles, status_pill_html
from traffic_mlops.frontend.views.home import render_home
from traffic_mlops.frontend.views.live_traffic import render_live_traffic
from traffic_mlops.frontend.views.monitoring import render_monitoring
from traffic_mlops.frontend.views.simulator import render_simulator

PAGES = [
    "Inicio",
    "Mapa en vivo",
    "Simulador",
    "Monitorizacion MLOps",
]

st.set_page_config(
    page_title="Euskadi Traffic MLOps",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_styles()

ok_health, health_data = call_api("/health", timeout=8)
ok_info, model_info = call_api("/model-info", timeout=8)
if not ok_info or not isinstance(model_info, dict):
    model_info = {}

ok_vision, vision_health = call_vision_api("/health", timeout=5)

if ok_health and isinstance(health_data, dict) and health_data.get("model_loaded"):
    core_pill = status_pill_html(
        f"API Core v{health_data.get('model_version')} (@champion)",
        ok=True,
    )
elif ok_health:
    core_pill = status_pill_html("API Core sin @champion", ok=False)
else:
    core_pill = status_pill_html("API Core no disponible", ok=False)

if ok_vision and isinstance(vision_health, dict) and vision_health.get("yolo_model_exists"):
    cams_n = int(vision_health.get("active_cameras") or vision_health.get("cameras_cached") or 0)
    vision_pill = status_pill_html(f"Vision YOLO activa ({cams_n} camaras)", ok=True)
elif ok_vision:
    vision_pill = status_pill_html("Vision API sin pesos YOLO", ok=False)
else:
    vision_pill = status_pill_html("Vision YOLO no disponible", ok=False)

# Allow cross-view jump buttons (e.g. from Inicio) to switch sidebar selection cleanly
requested_page = st.session_state.pop("nav_page", None)
if requested_page in PAGES:
    st.session_state["nav_radio"] = requested_page
elif st.session_state.get("nav_radio") not in PAGES:
    st.session_state["nav_radio"] = "Inicio"

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
          <p class="sidebar-title">Euskadi Traffic MLOps</p>
          <p class="sidebar-sub">Severidad vial y clima horario</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="sidebar-section">Navegacion</div>', unsafe_allow_html=True)
    selected_page = st.radio(
        "Secciones",
        PAGES,
        key="nav_radio",
        label_visibility="collapsed",
    )

    st.markdown('<div class="sidebar-section">Estado del sistema</div>', unsafe_allow_html=True)
    st.markdown(core_pill, unsafe_allow_html=True)
    st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
    st.markdown(vision_pill, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section">Servicios</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div style="font-size:0.84rem;line-height:1.75;">
          <a href="http://localhost:5000" target="_blank">MLflow Registry (:5000)</a><br>
          <a href="http://localhost:8080" target="_blank">Apache Airflow (:8080)</a><br>
          <a href="http://localhost:8000/docs" target="_blank">FastAPI Core (:8000/docs)</a><br>
          <a href="http://localhost:8001/docs" target="_blank">Vision API YOLO (:8001/docs)</a><br>
          <a href="http://localhost:3000/d/euskadi-traffic-mlops" target="_blank">
            Grafana Drift (:3000)
          </a><br>
          <a href="http://localhost:9001" target="_blank">MinIO Console (:9001)</a>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    f"""
    <div class="topbar">
      <div>
        <h1 class="topbar-title">{selected_page}</h1>
        <p class="topbar-sub">
          Prediccion de severidad vial en Euskadi enriquecida con clima horario Open-Meteo.
        </p>
      </div>
      <div>{core_pill}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if selected_page == "Inicio":
    render_home(model_info)
elif selected_page == "Mapa en vivo":
    render_live_traffic(model_info)
elif selected_page == "Simulador":
    render_simulator()
else:
    render_monitoring(model_info)
