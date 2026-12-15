"""View 2: What-If Severity Simulator with quick scenarios, context strip & Tornado XAI."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import streamlit as st

from traffic_mlops.frontend.api_client import call_api
from traffic_mlops.frontend.styles import (
    context_applied_html,
    explanation_tornado_html,
    probability_bars_html,
    severity_badge_html,
)

PROVINCE_COORDS: dict[str, tuple[float, float]] = {
    "BIZKAIA": (43.2630, -2.9350),
    "GIPUZKOA": (43.3183, -1.9812),
    "ARABA": (42.8467, -2.6716),
}

DAY_NAMES = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]

QUICK_SCENARIOS: list[tuple[str, dict[str, Any]]] = [
    (
        "Accidente lluvia A-8",
        {
            "sim_province": "BIZKAIA",
            "sim_type": "Accidente",
            "sim_cause": "Alcance",
            "sim_road": "A-8",
            "sim_city": "Bilbao",
            "sim_dir": "Irun",
            "sim_pk_start": 115.0,
            "sim_pk_end": 117.5,
            "sim_lat": 43.2630,
            "sim_lon": -2.9350,
            "sim_hour": 18,
            "sim_dow": 4,
            "sim_month": 11,
            "sim_manual_w": True,
            "sim_temp": 9.5,
            "sim_precip": 6.5,
            "sim_wind": 52.0,
        },
    ),
    (
        "Hielo bajo cero N-1",
        {
            "sim_province": "ARABA",
            "sim_type": "Meteorológica",
            "sim_cause": "Nieve / Hielo",
            "sim_road": "N-1",
            "sim_city": "Vitoria-Gasteiz",
            "sim_dir": "Burgos",
            "sim_pk_start": 342.0,
            "sim_pk_end": 349.0,
            "sim_lat": 42.8467,
            "sim_lon": -2.6716,
            "sim_hour": 7,
            "sim_dow": 1,
            "sim_month": 1,
            "sim_manual_w": True,
            "sim_temp": -1.5,
            "sim_precip": 3.2,
            "sim_wind": 45.0,
        },
    ),
    (
        "Obras diurnas AP-8",
        {
            "sim_province": "GIPUZKOA",
            "sim_type": "Obras",
            "sim_cause": "Obras",
            "sim_road": "AP-8",
            "sim_city": "Donostia / San Sebastián",
            "sim_dir": "Bilbao",
            "sim_pk_start": 24.0,
            "sim_pk_end": 25.0,
            "sim_lat": 43.3183,
            "sim_lon": -1.9812,
            "sim_hour": 11,
            "sim_dow": 2,
            "sim_month": 6,
            "sim_manual_w": True,
            "sim_temp": 20.0,
            "sim_precip": 0.0,
            "sim_wind": 12.0,
        },
    ),
    (
        "Retención N-637 (Clima DB)",
        {
            "sim_province": "BIZKAIA",
            "sim_type": "Retención",
            "sim_cause": "Circulación intensa",
            "sim_road": "N-637",
            "sim_city": "Erandio",
            "sim_dir": "Barakaldo",
            "sim_pk_start": 12.0,
            "sim_pk_end": 14.5,
            "sim_lat": 43.3040,
            "sim_lon": -2.9660,
            "sim_hour": 8,
            "sim_dow": 2,
            "sim_month": 12,
            "sim_manual_w": False,
        },
    ),
]


def _init_sim_defaults() -> None:
    now = datetime.now()
    defaults: dict[str, Any] = {
        "sim_province": "BIZKAIA",
        "sim_type": "Accidente",
        "sim_cause": "Alcance",
        "sim_road": "A-8",
        "sim_city": "Bilbao",
        "sim_dir": "Irun",
        "sim_pk_start": 115.0,
        "sim_pk_end": 116.5,
        "sim_lat": PROVINCE_COORDS["BIZKAIA"][0],
        "sim_lon": PROVINCE_COORDS["BIZKAIA"][1],
        "sim_hour": now.hour,
        "sim_dow": now.weekday(),
        "sim_month": now.month,
        "sim_manual_w": False,
        "sim_temp": 11.0,
        "sim_precip": 0.0,
        "sim_wind": 15.0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def render_simulator() -> None:
    """Render a 2-column Bento What-If simulator with Tornado XAI & effective context."""
    _init_sim_defaults()

    st.caption("Escenarios preconfigurados de prueba rápida")
    p_cols = st.columns(len(QUICK_SCENARIOS))
    for col, (label, preset) in zip(p_cols, QUICK_SCENARIOS, strict=False):
        if col.button(label, width="stretch"):
            st.session_state.update(preset)
            st.rerun()

    col_form, col_result = st.columns([1.08, 1.0], gap="medium")

    with col_form:
        with st.container(border=True):
            st.markdown(
                '<div class="bento-head">Parámetros del escenario</div>', unsafe_allow_html=True
            )
            c1, c2 = st.columns(2)
            province = c1.selectbox(
                "Provincia", ["BIZKAIA", "GIPUZKOA", "ARABA"], key="sim_province"
            )
            incidence_type = c2.selectbox(
                "Tipo",
                [
                    "Accidente",
                    "Obras",
                    "Retención",
                    "Seguridad vial",
                    "Meteorológica",
                    "Otras incidencias",
                ],
                key="sim_type",
            )

            c3, c4 = st.columns(2)
            cause = c3.selectbox(
                "Causa",
                [
                    "Alcance",
                    "Obras",
                    "Avería",
                    "Circulación intensa",
                    "Nieve / Hielo",
                    "Lluvia / Granizo",
                    "Obstáculo en calzada",
                    "Otros",
                ],
                key="sim_cause",
            )
            road = c4.text_input("Carretera", key="sim_road")

            c5, c6 = st.columns(2)
            city_town = c5.text_input("Municipio", key="sim_city")
            direction = c6.text_input("Sentido", key="sim_dir")

            c7, c8 = st.columns(2)
            pk_start = c7.number_input("PK inicio", 0.0, 500.0, step=0.5, key="sim_pk_start")
            pk_end = c8.number_input("PK fin", 0.0, 500.0, step=0.5, key="sim_pk_end")

            c9, c10 = st.columns(2)
            latitude = c9.number_input("Latitud", format="%.5f", key="sim_lat")
            longitude = c10.number_input("Longitud", format="%.5f", key="sim_lon")

            t1, t2, t3 = st.columns([1, 1.15, 1])
            hour = t1.slider("Hora", 0, 23, key="sim_hour")
            day_of_week = t2.selectbox(
                "Día de la semana",
                options=list(range(7)),
                format_func=lambda d: DAY_NAMES[d],
                key="sim_dow",
            )
            month = t3.slider("Mes", 1, 12, key="sim_month")

            with st.expander(
                "Condiciones meteorológicas manuales (opcional)",
                expanded=bool(st.session_state.get("sim_manual_w")),
            ):
                use_manual_weather = st.checkbox(
                    "Sobrescribir clima (si no, usa el Feature Store PostgreSQL)",
                    key="sim_manual_w",
                )
                w1, w2, w3 = st.columns(3)
                temp_c = w1.number_input("Temp. (°C)", step=0.5, key="sim_temp")
                precip_mm = w2.number_input(
                    "Lluvia 1h (mm)", min_value=0.0, step=0.5, key="sim_precip"
                )
                wind_gust_kmh = w3.number_input(
                    "Viento (km/h)", min_value=0.0, step=5.0, key="sim_wind"
                )

            submitted = st.button("Predecir severidad", type="primary", width="stretch")

    with col_result:
        with st.container(border=True):
            st.markdown(
                '<div class="bento-head">Inferencia, contexto efectivo y XAI</div>',
                unsafe_allow_html=True,
            )
            if submitted:
                payload: dict[str, Any] = {
                    "incidence_type": incidence_type,
                    "cause": cause,
                    "province": province,
                    "road": road,
                    "city_town": city_town,
                    "direction": direction,
                    "latitude": latitude,
                    "longitude": longitude,
                    "pk_start": pk_start,
                    "pk_end": pk_end,
                    "hour": hour,
                    "day_of_week": day_of_week,
                    "month": month,
                    "request_source": "streamlit_simulator",
                    "include_explanation": True,
                }
                if use_manual_weather:
                    payload.update(
                        {
                            "temp_c": float(temp_c),
                            "precip_mm": float(precip_mm),
                            "precip_3h_mm": float(precip_mm * 2.0),
                            "wind_gust_kmh": float(wind_gust_kmh),
                        }
                    )

                ok, resp = call_api("/predict", method="POST", payload=payload)
                if not ok:
                    st.error(f"Error en FastAPI: {resp}")
                else:
                    sev = str(resp["predicted_severity"])
                    probs = resp.get("probabilities") or {}
                    bars_html = probability_bars_html(
                        float(probs.get("BAJA", 0.0)) * 100.0,
                        float(probs.get("MEDIA", 0.0)) * 100.0,
                        float(probs.get("ALTA", 0.0)) * 100.0,
                        sev,
                    )
                    xai_html = explanation_tornado_html(resp.get("explanation"), predicted_sev=sev)
                    ctx_html = context_applied_html(resp.get("context_applied"))
                    st.markdown(
                        f"""
                        <div class="section-card" style="margin-bottom:0.4rem;">
                          <div style="display:flex;justify-content:space-between;align-items:center;
                                      gap:0.5rem;flex-wrap:wrap;">
                            <div>Nivel estimado: {severity_badge_html(sev)}</div>
                            <div style="font-size:0.82rem;color:#475569;">
                              Confianza: <strong>{resp["confidence"] * 100:.1f}%</strong> ·
                              Latencia: <strong>{resp["latency_ms"]:.1f} ms</strong> ·
                              Modelo <code>v{resp["model_version"]}</code>
                            </div>
                          </div>
                          {bars_html}
                          {xai_html}
                          {ctx_html}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                st.info(
                    "Selecciona un escenario preconfigurado arriba o ajusta los campos de la "
                    "izquierda y pulsa **Predecir severidad**. La API inyectará el clima horario "
                    "y la geometría vial OSM de esas coordenadas."
                )

            with st.expander("Criterio oficial de severidad (Trafikoa / DGT)", expanded=True):
                st.markdown(
                    """
                    | Clase | Nivel oficial (`incidenceLevel`) | Significado en carretera |
                    | :--- | :--- | :--- |
                    | **BAJA** | Blanco / Verde / Abierto | Circulación fluida sin retenciones |
                    | **MEDIA** | Amarillo / Precaución | Circulación condicionada o retención |
                    | **ALTA** | Rojo / Negro / Cerrado | Retención grave o corte total |

                    Fuentes oficiales: [Trafikoa](https://www.trafikoa.eus) ·
                    [Open Data Euskadi](https://opendata.euskadi.eus/api-traffic/?api=traffic) ·
                    [Niveles DGT](https://www.dgt.es/conoce-el-estado-del-trafico/recomendaciones-de-trafico/)
                    """
                )
