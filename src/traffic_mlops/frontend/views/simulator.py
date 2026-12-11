"""View 2: Unified What-If Simulator (Severity + Speed/Congestion + 24h Curve)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from traffic_mlops.frontend.api_client import call_api
from traffic_mlops.frontend.styles import (
    SEVERITY_COLORS,
    apply_dark_plotly_layout,
    congestion_badge_html,
    severity_badge_html,
)

PROVINCE_COORDS: dict[str, tuple[float, float]] = {
    "BIZKAIA": (43.2630, -2.9350),
    "GIPUZKOA": (43.3183, -1.9812),
    "ARABA": (42.8467, -2.6716),
}


def render_simulator() -> None:
    """Render the unified 2-column What-If Simulator."""
    col_form, col_out = st.columns([1, 1.15])

    with col_form:
        st.markdown("#### 🎛️ Escenario a simular")
        with st.form("unified_simulator_form"):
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
                "Día",
                options=list(range(7)),
                index=now.weekday(),
                format_func=lambda d: day_names[d],
            )
            month = t3.slider("Mes", 1, 12, now.month)

            with st.expander("🌦️ Sobrescribir clima o flujo manualmente (opcional)", expanded=False):
                use_manual = st.checkbox(
                    "Usar valores manuales (si no, usa Feature Store)", value=False
                )
                w1, w2, w3, w4 = st.columns(4)
                temp_c = w1.number_input("Temp (°C)", value=11.0, step=1.0)
                precip_mm = w2.number_input("Lluvia (mm)", min_value=0.0, value=0.0, step=0.5)
                wind_gust_kmh = w3.number_input(
                    "Rachas (km/h)", min_value=0.0, value=15.0, step=5.0
                )
                flow_speed_avg = w4.number_input(
                    "Vel. manual (km/h)", min_value=0.0, value=60.0, step=5.0
                )

            submitted = st.form_submit_button(
                "🚀 Calcular severidad y congestión", type="primary", width="stretch"
            )

    with col_out:
        st.markdown("#### 🎯 Diagnóstico combinado")
        if not submitted:
            st.info(
                "Configura el escenario y pulsa **Calcular severidad y congestión**. "
                "FastAPI combinará severidad, clima del Feature Store y el sensor "
                "de velocidad más cercano."
            )
            return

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
        if use_manual:
            payload.update(
                {
                    "temp_c": temp_c,
                    "precip_mm": precip_mm,
                    "precip_3h_mm": precip_mm * 2.0,
                    "wind_gust_kmh": wind_gust_kmh,
                    "flow_speed_avg": flow_speed_avg,
                    "enrich_from_feature_store": False,
                }
            )

        ok, resp = call_api("/predict", method="POST", payload=payload)
        if not ok:
            st.error(f"Error llamando a FastAPI: {resp}")
            return

        sev = str(resp["predicted_severity"])
        st.markdown(
            f"Severidad estimada: {severity_badge_html(sev)} &nbsp;·&nbsp; "
            f"Confianza: **{resp['confidence'] * 100:.1f}%** &nbsp;·&nbsp; "
            f"Latencia: **{resp['latency_ms']:.1f} ms**",
            unsafe_allow_html=True,
        )

        probs = resp.get("probabilities") or {}
        if probs:
            prob_df = pd.DataFrame(
                {"Severidad": list(probs.keys()), "Probabilidad": list(probs.values())}
            )
            fig_prob = px.bar(
                prob_df,
                x="Probabilidad",
                y="Severidad",
                orientation="h",
                color="Severidad",
                color_discrete_map=SEVERITY_COLORS,
                range_x=[0, 1],
                title="Probabilidad estimada por clase",
            )
            apply_dark_plotly_layout(fig_prob, height=220, legend_below=False)
            st.plotly_chart(fig_prob, width="stretch")

        cong = resp.get("congestion_context")
        if cong:
            st.markdown("##### 🚦 Velocidad y congestión esperada en el corredor cercano")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Vel. prevista", f"{cong.get('predicted_speed_kmh', 0):.1f} km/h")
            c2.metric("Flujo libre (p90)", f"{cong.get('free_flow_speed_kmh', 0):.1f} km/h")
            c3.metric("Congestión", f"{cong.get('congestion_index', 0) * 100:.0f} %")
            c4.metric(
                "Sensor",
                str(cong.get("meter_id", "-")),
                f"a {cong.get('distance_km', 0):.2f} km",
                delta_color="off",
            )
            lvl_str = str(cong.get("congestion_level", "-"))
            st.markdown(
                f"Estado del corredor: {congestion_badge_html(lvl_str)}",
                unsafe_allow_html=True,
            )

            day_req: dict[str, Any] = {
                "meter_id": str(cong["meter_id"]),
                "hour": int(hour),
                "day_of_week": int(day_of_week),
            }
            if use_manual:
                day_req.update(
                    {
                        "temp_c": float(temp_c),
                        "precip_mm": float(precip_mm),
                        "precip_3h_mm": float(precip_mm * 2.0),
                        "wind_gust_kmh": float(wind_gust_kmh),
                    }
                )
            ok_day, day_resp = call_api("/predict/congestion/day", method="POST", payload=day_req)
            if ok_day and day_resp.get("hourly"):
                df_h = pd.DataFrame(day_resp["hourly"])
                fig_h = px.line(
                    df_h,
                    x="hour",
                    y="predicted_speed_kmh",
                    markers=True,
                    title=f"Curva 24h en sensor {cong['meter_id']} bajo este escenario",
                    labels={"hour": "Hora", "predicted_speed_kmh": "Velocidad (km/h)"},
                )
                fig_h.update_traces(line={"color": "#38bdf8", "width": 2.5})
                fig_h.add_hline(
                    y=float(cong["free_flow_speed_kmh"]),
                    line_dash="dash",
                    line_color="#22c55e",
                    annotation_text="Flujo libre (p90)",
                    annotation_position="top left",
                )
                fig_h.add_vline(
                    x=int(hour),
                    line_dash="dot",
                    line_color="#ef4444",
                    annotation_text=f"{int(hour):02d}:00h",
                    annotation_position="bottom right",
                )
                apply_dark_plotly_layout(fig_h, height=250, legend_below=False)
                st.plotly_chart(fig_h, width="stretch")
        else:
            st.caption(
                "No hay sensores de velocidad perfilados a menos de 5 km de esas coordenadas."
            )
