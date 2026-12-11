"""View 1: Unified Traffic Control Center (Live Map + Inspector for Incidences, YOLO & Speed)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from traffic_mlops.frontend.api_client import (
    analyze_camera,
    call_api,
    decode_b64_image,
    fetch_and_score_live_incidences,
    get_active_meters,
    get_live_cameras,
    load_camera_history,
)
from traffic_mlops.frontend.styles import (
    apply_dark_plotly_layout,
    congestion_badge_html,
    kpi_card_html,
    severity_badge_html,
)

ROUTINE_TYPES = {"Puertos de montaña", "Vialidad invernal tramos"}


@st.cache_data(ttl=120, show_spinner=False)
def _cached_live_incidences(max_pages: int = 3) -> tuple[pd.DataFrame, str | None]:
    return fetch_and_score_live_incidences(max_pages=max_pages)


def _render_congestion_curve(hourly_rows: list[dict[str, Any]], meter_id: str, hour: int) -> None:
    df_h = pd.DataFrame(hourly_rows)
    if df_h.empty:
        return
    sel = df_h[df_h["hour"] == int(hour)].iloc[0]
    fig = px.line(
        df_h,
        x="hour",
        y="predicted_speed_kmh",
        markers=True,
        title=f"Perfil 24h — Sensor {meter_id}",
        labels={"hour": "Hora", "predicted_speed_kmh": "Velocidad (km/h)"},
    )
    fig.update_traces(line={"color": "#38bdf8", "width": 2.5}, marker={"size": 6})
    fig.add_hline(
        y=float(sel["free_flow_speed_kmh"]),
        line_dash="dash",
        line_color="#22c55e",
        annotation_text=f"Flujo libre {sel['free_flow_speed_kmh']:.0f} km/h",
        annotation_position="top left",
    )
    fig.add_vline(
        x=int(hour),
        line_dash="dot",
        line_color="#ef4444",
        annotation_text=f"{int(hour):02d}:00h ({sel['predicted_speed_kmh']:.0f} km/h)",
        annotation_position="bottom right",
    )
    apply_dark_plotly_layout(fig, height=270, legend_below=False)
    st.plotly_chart(fig, width="stretch")


def _render_camera_inspector(camera_id: str, meta_label: str) -> None:
    st.markdown(f"**📷 {meta_label}**")
    c_opt, c_ref = st.columns([3, 1])
    show_boxes = c_opt.checkbox("Mostrar cajas YOLOv8n", value=True, key=f"yolo_box_{camera_id}")
    if c_ref.button("🔄 Foto", key=f"ref_cam_{camera_id}", width="stretch"):
        analyze_camera.clear()
        st.rerun()

    ok, res = analyze_camera(camera_id)
    if not ok or not res.get("found"):
        st.warning("Esta cámara no devolvió imagen activa en este instante.")
        return

    img_bytes = decode_b64_image(
        res.get("annotated_image_b64") if show_boxes else res.get("original_image_b64")
    )
    if img_bytes is None:
        img_bytes = decode_b64_image(res.get("original_image_b64"))

    if img_bytes:
        st.image(img_bytes, width="stretch")

    yolo = res.get("yolo") or {}
    cv = res.get("cv_features") or {}
    labels = res.get("labels") or {}

    m1, m2, m3 = st.columns(3)
    m1.metric(
        "Vehículos (YOLO)",
        f"{yolo.get('vehicle_count', 0)}",
        str(yolo.get("traffic_level", "-")),
        delta_color="off",
    )
    m2.metric(
        "Luz",
        labels.get("luz", "-"),
        f"{cv.get('cam_brightness_mean', 0):.0f}/255",
        delta_color="off",
    )
    m3.metric(
        "Visibilidad",
        str(labels.get("visibilidad", "-")).split(" (")[0],
        f"{cv.get('cam_fog_visibility_score', 0):.2f}/1",
        delta_color="off",
    )
    res_str = f"{cv.get('image_width', '?')}×{cv.get('image_height', '?')}"
    st.caption(
        f"Desglose: {yolo.get('cars', 0)} coches · {yolo.get('heavy_vehicles', 0)} pesados · "
        f"{yolo.get('motorcycles', 0)} motos · Resolución {res_str}"
    )

    hist = load_camera_history(camera_id)
    if not hist.empty:
        st.caption(f"Historial horario en DW ({len(hist)} capturas)")
        st.line_chart(
            hist.set_index("captured_at")[["vehicle_count"]].rename(
                columns={"vehicle_count": "Vehículos"}
            ),
            height=150,
        )


def _render_meter_inspector(meter_row: dict[str, Any]) -> None:
    mid = str(meter_row["meter_id"])
    st.markdown(f"**🚦 Sensor `{mid}` · {meter_row.get('description') or 'Bilbao'}**")

    day_names = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]
    now = datetime.now()
    c1, c2 = st.columns(2)
    day_idx = c1.selectbox(
        "Día",
        options=list(range(7)),
        index=now.weekday(),
        format_func=lambda d: day_names[d],
        key=f"m_day_{mid}",
    )
    hour_val = c2.slider("Hora", 0, 23, now.hour, key=f"m_hr_{mid}")

    ok, day_resp = call_api(
        "/predict/congestion/day",
        method="POST",
        payload={"meter_id": mid, "hour": int(hour_val), "day_of_week": int(day_idx)},
    )
    if not ok or not day_resp.get("hourly"):
        st.warning("No se pudo calcular la predicción para este sensor.")
        return

    hourly = day_resp["hourly"]
    sel = [h for h in hourly if int(h["hour"]) == int(hour_val)][0]
    st.markdown(
        f"Estado a las **{hour_val:02d}:00**: {congestion_badge_html(sel['congestion_level'])}",
        unsafe_allow_html=True,
    )
    k1, k2, k3 = st.columns(3)
    k1.metric("Vel. estimada", f"{sel['predicted_speed_kmh']:.1f} km/h")
    k2.metric("Flujo libre (p90)", f"{sel['free_flow_speed_kmh']:.1f} km/h")
    k3.metric("Congestión", f"{sel['congestion_index'] * 100:.0f} %")
    _render_congestion_curve(hourly, mid, int(hour_val))


def _render_incidence_inspector(inc: dict[str, Any]) -> None:
    st.markdown(f"**⚠️ {inc.get('carretera')} ({inc.get('provincia')}) · {inc.get('tipo')}**")
    st.caption(
        f"Causa: {inc.get('causa')} · Municipio: {inc.get('municipio')} · Fecha: {inc.get('fecha')}"
    )

    pred_sev = str(inc.get("severidad_predicha") or "-")
    off_sev = inc.get("severidad_oficial")
    off_html = severity_badge_html(str(off_sev)) if off_sev else "<span>Sin etiqueta</span>"
    st.markdown(
        f"Predicha: {severity_badge_html(pred_sev)} &nbsp;·&nbsp; "
        f"Oficial: {off_html} &nbsp;·&nbsp; Confianza: **{inc.get('confianza', 0):.1f}%**",
        unsafe_allow_html=True,
    )

    cong = inc.get("congestion_context")
    if isinstance(cong, dict):
        dist_txt = f"{cong.get('distance_km', 0):.2f} km"
        st.markdown(
            f"**Tráfico cercano (`{cong.get('meter_id')}`, a {dist_txt}):** "
            f"**{cong.get('predicted_speed_kmh', 0):.1f} km/h** · "
            f"{congestion_badge_html(str(cong.get('congestion_level', '-')))}",
            unsafe_allow_html=True,
        )

    lat, lon = inc.get("lat"), inc.get("lon")
    if lat is not None and lon is not None and pd.notna(lat) and pd.notna(lon):
        if st.button("📷 Inspeccionar cámara YOLO cercana", key=f"btn_cam_{inc['incidence_id']}"):
            st.session_state[f"show_inc_cam_{inc['incidence_id']}"] = True

        if st.session_state.get(f"show_inc_cam_{inc['incidence_id']}"):
            ok, corr = call_api(
                "/corridor/status",
                params={
                    "lat": float(lat),
                    "lon": float(lon),
                    "province": str(inc.get("provincia") or "BIZKAIA"),
                    "include_camera_image": "true",
                },
                timeout=15,
            )
            if ok and corr.get("nearest_camera") and corr["nearest_camera"].get("found"):
                cam = corr["nearest_camera"]
                img = decode_b64_image(
                    cam.get("annotated_image_b64") or cam.get("original_image_b64")
                )
                yolo = cam.get("yolo") or {}
                v_cnt = yolo.get("vehicle_count", 0)
                t_lvl = yolo.get("traffic_level", "-")
                st.caption(
                    f"Cámara **{cam.get('camera_name') or cam.get('camera_id')}** "
                    f"(a {cam.get('distance_km', 0):.2f} km) · "
                    f"YOLOv8n: **{v_cnt} vehículos** ({t_lvl})"
                )
                if img:
                    st.image(img, width="stretch")
            else:
                st.info("No hay cámaras con imagen activa en un radio de 15 km.")


def render_control_center(model_info: dict[str, Any]) -> None:
    """Render the unified Control Room view combining live map, inspector, and table."""
    inc_df, inc_err = _cached_live_incidences(max_pages=3)
    live_cams = get_live_cameras(only_active=True)
    meters = get_active_meters()

    # Top KPI strip (4 compact cards)
    n_inc = 0 if inc_df.empty else int((~inc_df["tipo"].isin(ROUTINE_TYPES)).sum())
    avg_ff = (
        round(sum(float(m.get("free_flow_speed_kmh") or 0) for m in meters) / len(meters), 1)
        if meters
        else 0.0
    )
    sev_ver = model_info.get("model_version") or "-"
    cong_ver = model_info.get("congestion_model_version") or "-"

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        kpi_card_html("Incidencias en carretera", str(n_inc), "API viva Open Data Euskadi"),
        unsafe_allow_html=True,
    )
    k2.markdown(
        kpi_card_html(
            "Sensores velocidad activos", str(len(meters)), f"Flujo libre medio {avg_ff} km/h"
        ),
        unsafe_allow_html=True,
    )
    k3.markdown(
        kpi_card_html("Cámaras YOLO activas", str(len(live_cams)), "Bizkaimove · YOLOv8n CPU"),
        unsafe_allow_html=True,
    )
    k4.markdown(
        kpi_card_html("Modelos @champion", f"v{sev_ver} · v{cong_ver}", "Severidad · Congestión"),
        unsafe_allow_html=True,
    )

    if inc_err:
        st.warning(inc_err)

    # Compact control bar
    c_l1, c_l2, c_l3, c_l4, c_ref, c_pop = st.columns([1.15, 1.15, 1.15, 1.35, 1.1, 0.9])
    show_inc = c_l1.toggle("Incidencias", value=True)
    show_cams = c_l2.toggle("Cámaras", value=True)
    show_meters = c_l3.toggle("Sensores", value=True)
    exclude_routine = c_l4.checkbox("Sin puertos", value=True)
    if c_ref.button("🔄 Actualizar", width="stretch"):
        _cached_live_incidences.clear()
        get_live_cameras.clear()
        get_active_meters.clear()
        st.rerun()
    with c_pop.popover("ℹ️ Info"):
        st.markdown(
            "**Escala oficial Trafikoa / DGT (`incidenceLevel`):**  \n"
            "- 🟢 **BAJA:** Blanco/Verde/Abierto (fluido)  \n"
            "- 🟠 **MEDIA:** Amarillo/Precaución (condicionado)  \n"
            "- 🔴 **ALTA:** Rojo/Negro/Cerrado (retención grave o corte)  \n\n"
            "[Trafikoa](https://www.trafikoa.eus) · "
            "[Open Data Euskadi](https://opendata.euskadi.eus/api-traffic/?api=traffic)"
        )

    # Filter incidences
    filtered_inc = inc_df.copy()
    if not filtered_inc.empty and exclude_routine:
        filtered_inc = filtered_inc[~filtered_inc["tipo"].isin(ROUTINE_TYPES)].copy()

    # Build unified map DataFrame across toggled layers
    map_rows: list[dict[str, Any]] = []
    if show_meters and meters:
        for m in meters:
            if m.get("latitude") is None or m.get("longitude") is None:
                continue
            map_rows.append(
                {
                    "entity_type": "Sensor",
                    "entity_id": str(m["meter_id"]),
                    "lat": float(m["latitude"]),
                    "lon": float(m["longitude"]),
                    "capa": "Sensor velocidad",
                    "etiqueta": f"🚦 Sensor {m['meter_id']} · {m.get('description') or 'Bilbao'}",
                    "size": 11,
                }
            )
    if show_cams and live_cams:
        for cam in live_cams:
            cname = cam.get("camera_name") or cam["camera_id"]
            croad = cam.get("road") or "-"
            map_rows.append(
                {
                    "entity_type": "Cámara",
                    "entity_id": str(cam["camera_id"]),
                    "lat": float(cam["latitude"]),
                    "lon": float(cam["longitude"]),
                    "capa": "Cámara YOLO",
                    "etiqueta": f"📷 {cname} · {croad}",
                    "size": 11,
                }
            )
    if show_inc and not filtered_inc.empty:
        geo_inc = filtered_inc.dropna(subset=["lat", "lon"])
        for _, r in geo_inc.iterrows():
            sev = str(r.get("severidad_predicha") or "MEDIA")
            map_rows.append(
                {
                    "entity_type": "Incidencia",
                    "entity_id": str(r["incidence_id"]),
                    "lat": float(r["lat"]),
                    "lon": float(r["lon"]),
                    "capa": f"Incidencia ({sev})",
                    "etiqueta": f"⚠️ {r['carretera']} ({r['provincia']}) · {r['tipo']} → {sev}",
                    "size": 14,
                }
            )

    col_map, col_insp = st.columns([3, 2])
    entity_keys = [(r["entity_type"], r["entity_id"]) for r in map_rows]
    entity_labels = {(r["entity_type"], r["entity_id"]): r["etiqueta"] for r in map_rows}

    if (
        "selected_entity" not in st.session_state
        or st.session_state["selected_entity"] not in entity_keys
    ):
        if entity_keys:
            # Prefer starting on an active camera or incidence for rich immediate preview
            cam_first = next((k for k in entity_keys if k[0] == "Cámara"), entity_keys[0])
            st.session_state["selected_entity"] = cam_first

    with col_map:
        if not map_rows:
            st.info("Activa al menos una capa para visualizar el mapa.")
        else:
            map_df = pd.DataFrame(map_rows)
            color_map = {
                "Cámara YOLO": "#38bdf8",
                "Sensor velocidad": "#a855f7",
                "Incidencia (BAJA)": "#22c55e",
                "Incidencia (MEDIA)": "#f59e0b",
                "Incidencia (ALTA)": "#ef4444",
            }
            fig_master = px.scatter_map(
                map_df,
                lat="lat",
                lon="lon",
                color="capa",
                color_discrete_map=color_map,
                hover_name="etiqueta",
                custom_data=["entity_type", "entity_id"],
                size="size",
                size_max=15,
                zoom=8.8,
                center={"lat": 43.16, "lon": -2.72},
                map_style="carto-darkmatter",
            )
            fig_master.update_layout(clickmode="event+select")
            apply_dark_plotly_layout(fig_master, height=470, legend_below=True)
            event = st.plotly_chart(
                fig_master,
                width="stretch",
                on_select="rerun",
                selection_mode="points",
                key="master_control_map",
            )
            pts = (
                event.selection.get("points", [])
                if event and getattr(event, "selection", None)
                else []
            )
            if pts and pts[0].get("customdata"):
                cd = pts[0]["customdata"]
                clicked = (str(cd[0]), str(cd[1]))
                if clicked in entity_keys and clicked != st.session_state.get("_last_master_click"):
                    st.session_state["_last_master_click"] = clicked
                    st.session_state["selected_entity"] = clicked
                    st.rerun()

    with col_insp:
        st.markdown("#### 🔍 Panel Inspector")
        if not entity_keys:
            st.info("No hay elementos disponibles para inspeccionar.")
        else:
            cur_sel = st.session_state["selected_entity"]
            picked = st.selectbox(
                "Elemento seleccionado (o haz clic en el mapa)",
                options=entity_keys,
                index=entity_keys.index(cur_sel),
                format_func=lambda k: entity_labels.get(k, f"{k[0]} {k[1]}"),
                key="inspector_entity_picker",
            )
            if picked != cur_sel:
                st.session_state["selected_entity"] = picked
                st.rerun()

            etype, eid = picked
            if etype == "Cámara":
                _render_camera_inspector(eid, entity_labels.get(picked, eid))
            elif etype == "Sensor":
                meter_obj = next((m for m in meters if str(m["meter_id"]) == eid), None)
                if meter_obj:
                    _render_meter_inspector(meter_obj)
            elif etype == "Incidencia" and not filtered_inc.empty:
                inc_match = filtered_inc[filtered_inc["incidence_id"].astype(str) == eid]
                if not inc_match.empty:
                    _render_incidence_inspector(inc_match.iloc[0].to_dict())

    with st.expander(
        "📋 Explorador de incidencias y comparativa Oficial vs Predicho", expanded=False
    ):
        if filtered_inc.empty:
            st.info("No hay incidencias cargadas para los filtros actuales.")
        else:
            labeled = filtered_inc[filtered_inc["severidad_oficial"].notna()]
            if not labeled.empty:
                acc = float((labeled["coincide"] == "✅").mean()) * 100.0
                st.caption(
                    f"Acierto en vivo sobre **{len(labeled)}** incidencias etiquetadas: "
                    f"**{acc:.1f}%**"
                )
            cols = [
                c
                for c in [
                    "fecha",
                    "provincia",
                    "carretera",
                    "municipio",
                    "tipo",
                    "causa",
                    "nivel_oficial",
                    "severidad_oficial",
                    "severidad_predicha",
                    "coincide",
                    "confianza",
                ]
                if c in filtered_inc.columns
            ]
            st.dataframe(filtered_inc[cols], width="stretch", hide_index=True)
