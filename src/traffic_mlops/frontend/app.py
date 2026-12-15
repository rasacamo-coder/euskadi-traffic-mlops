"""Streamlit entrypoint with Nordic editorial sidebar for Euskadi Traffic MLOps."""

from __future__ import annotations

import html

import streamlit as st

from traffic_mlops.frontend.api_client import call_api, call_vision_api, get_service_links
from traffic_mlops.frontend.styles import inject_styles, status_pill_html
from traffic_mlops.frontend.views.home import render_home
from traffic_mlops.frontend.views.live_traffic import render_live_traffic
from traffic_mlops.frontend.views.monitoring import render_monitoring
from traffic_mlops.frontend.views.simulator import render_simulator

PAGES = [
    "Inicio",
    "Mapa en vivo",
    "Simulador",
    "Monitorización MLOps",
]

PAGE_SUBTITLES = {
    "Mapa en vivo": (
        "Scoring en tiempo real sobre Open Data Euskadi, explicabilidad XAI y verificación YOLOv8n."
    ),
    "Simulador": (
        "Inferencia contrafactual What-If enriquecida con clima horario provincial de Open-Meteo."
    ),
    "Monitorización MLOps": (
        "Drift estadístico en Grafana, variables globales, benchmark multi-año "
        "y reportes Evidently."
    ),
}

_BRAND_SVG = """
<svg width="34" height="34" viewBox="0 0 34 34" fill="none" xmlns="http://www.w3.org/2000/svg"
     style="flex-shrink:0;border-radius:8px;box-shadow:0 2px 6px rgba(15,23,42,0.18);">
  <rect width="34" height="34" rx="8" fill="#0f172a"/>
  <path d="M8 11H16.5M8 17H14.5M8 23H16.5" stroke="#38bdf8" stroke-width="2.3"
        stroke-linecap="round"/>
  <path d="M19.5 11H26.5M23 11V23" stroke="#f8fafc" stroke-width="2.3" stroke-linecap="round"/>
</svg>
""".strip()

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
    vision_pill = status_pill_html(f"Visión YOLO ({cams_n} cámaras)", ok=True)
elif ok_vision:
    vision_pill = status_pill_html("Vision API sin pesos YOLO", ok=False)
else:
    vision_pill = status_pill_html("Visión YOLO no disponible", ok=False)

requested_page = st.session_state.pop("nav_page", None)
if requested_page in PAGES:
    st.session_state["nav_radio"] = requested_page
elif st.session_state.get("nav_radio") not in PAGES:
    st.session_state["nav_radio"] = "Inicio"

with st.sidebar:
    st.markdown(
        f"""
        <div class="sidebar-brand">
          {_BRAND_SVG}
          <div>
            <p class="sidebar-title">Euskadi Traffic</p>
            <p class="sidebar-sub">Triaje vial · MLOps</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="sidebar-section">Navegación</div>', unsafe_allow_html=True)
    selected_page = st.radio(
        "Secciones",
        PAGES,
        key="nav_radio",
        label_visibility="collapsed",
    )

    st.markdown('<div class="sidebar-section">Estado del sistema</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="status-stack">{core_pill}{vision_pill}</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="sidebar-section">Servicios de plataforma</div>', unsafe_allow_html=True
    )
    chips_html = "".join(
        f'<a class="service-chip" href="{html.escape(url)}" target="_blank">'
        f"<span>{html.escape(label)}</span>"
        f'<span class="service-port">{html.escape(port)}</span>'
        "</a>"
        for label, port, url in get_service_links()
    )
    st.markdown(f'<div class="service-chips">{chips_html}</div>', unsafe_allow_html=True)

if selected_page != "Inicio":
    subtitle = PAGE_SUBTITLES.get(selected_page, "")
    st.markdown(
        f"""
        <div class="topbar">
          <div>
            <h1 class="topbar-title">{html.escape(selected_page)}</h1>
            <p class="topbar-sub">{html.escape(subtitle)}</p>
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
