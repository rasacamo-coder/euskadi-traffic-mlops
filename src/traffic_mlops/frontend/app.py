"""Streamlit entrypoint with clean Top App Bar navigation for Euskadi Traffic MLOps."""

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
    "Centro de Control",
    "Monitorización (Grafana & Evidently)",
    "Simulador",
]

_BRAND_SVG = """
<svg width="36" height="36" viewBox="0 0 34 34" fill="none" xmlns="http://www.w3.org/2000/svg"
     style="flex-shrink:0;border-radius:9px;box-shadow:0 2px 8px rgba(15,23,42,0.18);">
  <rect width="34" height="34" rx="8" fill="#0f172a"/>
  <path d="M8 11H16.5M8 17H14.5M8 23H16.5" stroke="#38bdf8" stroke-width="2.3"
        stroke-linecap="round"/>
  <path d="M19.5 11H26.5M23 11V23" stroke="#f8fafc" stroke-width="2.3" stroke-linecap="round"/>
</svg>
""".strip()

st.set_page_config(
    page_title="Euskadi Traffic MLOps",
    layout="wide",
    initial_sidebar_state="collapsed",
)

inject_styles()

ok_health, health_data = call_api("/health", timeout=8)
ok_info, model_info = call_api("/model-info", timeout=8)
if not ok_info or not isinstance(model_info, dict):
    model_info = {}

ok_vision, vision_health = call_vision_api("/health", timeout=5)

feat_ver = model_info.get("feature_set_version")
ver_num = health_data.get("model_version") if ok_health and isinstance(health_data, dict) else None
if ok_health and isinstance(health_data, dict) and health_data.get("model_loaded"):
    ver_suffix = f" · {feat_ver}" if feat_ver else ""
    core_pill = status_pill_html(f"@champion v{ver_num}{ver_suffix}", ok=True)
elif ok_health:
    core_pill = status_pill_html("API Core sin @champion", ok=False)
else:
    core_pill = status_pill_html("API Core no disponible", ok=False)

if ok_vision and isinstance(vision_health, dict) and vision_health.get("yolo_model_exists"):
    cams_n = int(vision_health.get("active_cameras") or vision_health.get("cameras_cached") or 0)
    vision_pill = status_pill_html(f"YOLOv8n ({cams_n} cámaras)", ok=True)
elif ok_vision:
    vision_pill = status_pill_html("Vision API sin pesos YOLO", ok=False)
else:
    vision_pill = status_pill_html("Visión YOLO no disponible", ok=False)

# Handle optional deep-link ?inc=<incidence_id> once before resolving navigation
raw_q_inc = st.query_params.get("inc")
q_inc = str(raw_q_inc).strip() if raw_q_inc else ""
if q_inc and q_inc != st.session_state.get("_handled_query_inc"):
    st.session_state["_handled_query_inc"] = q_inc
    st.session_state["focus_incidence_id"] = q_inc
    st.session_state["nav_page"] = "Centro de Control"

# Resolve target page before instantiating st.segmented_control
requested_page = st.session_state.pop("nav_page", None)
if requested_page in PAGES:
    st.session_state["top_nav_seg"] = requested_page
    st.session_state["active_page"] = requested_page
elif st.session_state.get("top_nav_seg") not in PAGES:
    default_p = st.session_state.get("active_page")
    st.session_state["top_nav_seg"] = default_p if default_p in PAGES else PAGES[0]

top_left, top_right = st.columns([1.22, 1.78], vertical_alignment="center")
with top_left:
    st.markdown(
        f"""
        <div class="app-brand">
          {_BRAND_SVG}
          <div>
            <p class="app-brand-title">Euskadi Traffic MLOps</p>
            <p class="app-brand-sub">
              Triaje predictivo · XAI · Visión CCTV YOLOv8n
            </p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with top_right:
    pill_col, pop_col = st.columns([3.2, 0.85], vertical_alignment="center")
    pill_col.markdown(
        f'<div class="status-row">{core_pill}{vision_pill}</div>',
        unsafe_allow_html=True,
    )
    with pop_col:
        with st.popover("Servicios", width="stretch"):
            chips_html = "".join(
                f'<a class="service-chip" href="{html.escape(url)}" target="_blank">'
                f"<span>{html.escape(label)}</span>"
                f'<span class="service-port">{html.escape(port)}</span>'
                "</a>"
                for label, port, url in get_service_links()
            )
            st.markdown(f'<div class="service-chips">{chips_html}</div>', unsafe_allow_html=True)

chosen_page = st.segmented_control(
    "Navegación",
    PAGES,
    selection_mode="single",
    required=True,
    key="top_nav_seg",
    label_visibility="collapsed",
    width="stretch",
)
selected_page = (
    chosen_page if chosen_page in PAGES else st.session_state.get("active_page", PAGES[0])
)
st.session_state["active_page"] = selected_page
st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)

if selected_page == "Inicio":
    render_home(model_info, vision_health if isinstance(vision_health, dict) else {})
elif selected_page == "Centro de Control":
    render_live_traffic(model_info)
elif selected_page == "Monitorización (Grafana & Evidently)":
    render_monitoring(model_info)
else:
    render_simulator()
