"""View 2: Clean What-If Severity Simulator with Trafikoa official criteria."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from traffic_mlops.frontend.api_client import call_api
from traffic_mlops.frontend.styles import (
    SEVERITY_COLORS,
    apply_clean_plotly_layout,
    severity_badge_html,
)

PROVINCE_COORDS: dict[str, tuple[float, float]] = {
    "BIZKAIA": (43.2630, -2.9350),
    "GIPUZKOA": (43.3183, -1.9812),
    "ARABA": (42.8467, -2.6716),
}


def render_simulator() -> None:
    """Render a clean 2-column scenario simulator for road severity prediction."""
    col_form, col_result = st.columns([1, 1.05])

    with col_form:
        st.markdown("#### Escenario de incidencia")
        with st.form("severity_simulator_form"):
            c1, c2, c3 = st.columns(3)
            province = c1.selectbox("Provincia", ["BIZKAIA", "GIPUZKOA", "ARABA"])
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
            )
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
            )

            c4, c5, c6 = st.columns(3)
            road = c4.text_input("Carretera", value="A-8")
            city_town = c5.text_input("Municipio", value="Bilbao")
            direction = c6.text_input("Sentido", value="Irun")

            dlat, dlon = PROVINCE_COORDS[province]
            c7, c8, c9, c10 = st.columns(4)
            pk_start = c7.number_input("PK inicio", 0.0, 500.0, 115.0, step=0.5)
            pk_end = c8.number_input("PK fin", 0.0, 500.0, 116.5, step=0.5)
            latitude = c9.number_input("Latitud", value=dlat, format="%.5f")
            longitude = c10.number_input("Longitud", value=dlon, format="%.5f")

            now = datetime.now()
            day_names = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]
            t1, t2, t3 = st.columns(3)
            hour = t1.slider("Hora", 0, 23, now.hour)
            day_of_week = t2.selectbox(
                "Dia de la semana",
                options=list(range(7)),
                index=now.weekday(),
                format_func=lambda d: day_names[d],
            )
            month = t3.slider("Mes", 1, 12, now.month)

            with st.expander("Condiciones meteorologicas (opcional)", expanded=False):
                use_manual_weather = st.checkbox(
                    "Especificar clima manualmente (si no, consulta la observacion de PostgreSQL)",
                    value=False,
                )
                w1, w2, w3 = st.columns(3)
                temp_c = w1.number_input("Temperatura (C)", value=11.0, step=0.5)
                precip_mm = w2.number_input("Lluvia 1h (mm)", min_value=0.0, value=0.0, step=0.5)
                wind_gust_kmh = w3.number_input(
                    "Rachas viento (km/h)", min_value=0.0, value=15.0, step=5.0
                )

            submitted = st.form_submit_button("Predecir severidad", type="primary", width="stretch")

    with col_result:
        st.markdown("#### Resultado de la prediccion")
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
            }
            if use_manual_weather:
                payload.update(
                    {
                        "temp_c": float(temp_c),
                        "precip_mm": float(precip_mm),
                        "precip_3h_mm": float(precip_mm * 2.0),
                        "wind_gust_kmh": float(wind_gust_kmh),
                        "enrich_from_feature_store": False,
                    }
                )

            ok, resp = call_api("/predict", method="POST", payload=payload)
            if not ok:
                st.error(f"Error en FastAPI: {resp}")
            else:
                sev = str(resp["predicted_severity"])
                st.markdown(
                    f"Nivel estimado: {severity_badge_html(sev)} &nbsp;&nbsp;|&nbsp;&nbsp; "
                    f"Confianza: **{resp['confidence'] * 100:.1f}%** &nbsp;&nbsp;|&nbsp;&nbsp; "
                    f"Latencia: **{resp['latency_ms']:.1f} ms** "
                    f"(modelo `v{resp['model_version']}`)",
                    unsafe_allow_html=True,
                )
                probs = resp.get("probabilities") or {}
                if probs:
                    prob_df = pd.DataFrame(
                        {"Severidad": list(probs.keys()), "Probabilidad": list(probs.values())}
                    )
                    fig = px.bar(
                        prob_df,
                        x="Probabilidad",
                        y="Severidad",
                        orientation="h",
                        color="Severidad",
                        color_discrete_map=SEVERITY_COLORS,
                        range_x=[0, 1],
                        title="Probabilidad estimada por clase",
                    )
                    apply_clean_plotly_layout(fig, height=230, legend_below=False)
                    fig.update_layout(showlegend=False)
                    st.plotly_chart(fig, width="stretch")
                    st.caption(
                        "La confianza refleja la probabilidad asignada a la clase ganadora "
                        "para este escenario (mayor dispersion implica mayor ambiguedad)."
                    )
        else:
            st.info(
                "Completa el escenario a la izquierda y pulsa Predecir severidad. "
                "La API enriquecera automaticamente la peticion con la observacion meteorologica "
                "horaria de la provincia si no se indica clima manual."
            )

        with st.expander("Criterio oficial de severidad (Trafikoa / DGT)", expanded=True):
            st.markdown(
                """
                | Clase | Nivel oficial (`incidenceLevel`) | Significado en carretera |
                | :--- | :--- | :--- |
                | **BAJA** | Blanco / Verde / Abierto | Circulacion fluida sin retenciones |
                | **MEDIA** | Amarillo / Precaucion | Circulacion condicionada o retencion |
                | **ALTA** | Rojo / Negro / Cerrado | Retencion grave o corte total |

                Fuentes oficiales: [Trafikoa](https://www.trafikoa.eus) ·
                [Open Data Euskadi](https://opendata.euskadi.eus/api-traffic/?api=traffic) ·
                [Niveles DGT](https://www.dgt.es/conoce-el-estado-del-trafico/recomendaciones-de-trafico/)
                """
            )
