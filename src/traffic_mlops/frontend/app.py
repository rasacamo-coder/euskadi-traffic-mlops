"""Streamlit dashboard for simulating, scoring, and monitoring Euskadi traffic incidences."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any

import boto3
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
import streamlit.components.v1 as components
from sqlalchemy import create_engine, text

from traffic_mlops.config import get_settings
from traffic_mlops.features.preprocessing import (
    clean_coordinates,
    normalize_province,
    normalize_road,
    normalize_severity_level,
)
from traffic_mlops.ingestion.api_client import EuskadiTrafficClient
from traffic_mlops.ingestion.enrichment_loader import EnrichmentLoader, normalize_camera_record
from traffic_mlops.vision.camera_cv import (
    describe_camera_features,
    extract_camera_cv_features,
    find_nearest_cameras,
)
from traffic_mlops.vision.yolo_detector import detect_vehicles, render_yolo_detections

st.set_page_config(
    page_title="Euskadi Traffic MLOps",
    page_icon="🚦",
    layout="wide",
)

settings = get_settings()
API_URL = settings.api_base_url.rstrip("/")

PROVINCE_COORDS: dict[str, tuple[float, float]] = {
    "BIZKAIA": (43.2630, -2.9350),
    "GIPUZKOA": (43.3183, -1.9812),
    "ARABA": (42.8467, -2.6716),
}

SEVERITY_COLORS = {
    "BAJA": "#2ecc71",
    "MEDIA": "#f39c12",
    "ALTA": "#e74c3c",
}

ROUTINE_TYPES = {"Puertos de montaña", "Vialidad invernal tramos"}


def fetch_api_json(path: str, method: str = "GET", payload: Any = None) -> tuple[bool, Any]:
    url = f"{API_URL}{path}"
    try:
        if method == "POST":
            resp = requests.post(url, json=payload, timeout=20)
        else:
            resp = requests.get(url, timeout=10)
        if resp.ok:
            return True, resp.json()
        return False, resp.json().get("detail", resp.text)
    except Exception as exc:
        return False, str(exc)


@st.cache_resource
def get_db_engine():
    return create_engine(settings.dw_sqlalchemy_url, pool_pre_ping=True)


@st.cache_resource
def get_s3_client():
    return boto3.client(
        "s3",
        endpoint_url=settings.minio_endpoint,
        aws_access_key_id=settings.aws_access_key_id,
        aws_secret_access_key=settings.aws_secret_access_key,
        region_name=settings.aws_default_region,
    )


@st.cache_data(ttl=3600)
def get_cameras_catalog() -> pd.DataFrame:
    """Load reprojected WGS84 camera catalog from PostgreSQL or live API fallback."""
    try:
        df = EnrichmentLoader(settings).load_cameras_dataframe()
        if not df.empty:
            return df
    except Exception:
        pass
    try:
        raw_cams = EuskadiTrafficClient().fetch_cameras(max_pages=25)
        cleaned = [normalize_camera_record(c) for c in raw_cams]
        return pd.DataFrame(cleaned).dropna(subset=["latitude", "longitude"])
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=300, show_spinner=False)
def probe_camera_urls(urls: tuple[str, ...]) -> dict[str, bool]:
    """Check in parallel (~1s) which camera image URLs currently serve live images."""

    def _check(url: str) -> tuple[str, bool]:
        try:
            r = requests.head(url, timeout=4, allow_redirects=True)
            ct = str(r.headers.get("Content-Type") or "").lower()
            cl = int(r.headers.get("Content-Length") or 0)
            return url, (r.status_code == 200 and "image/" in ct and cl > 1000)
        except Exception:
            return url, False

    results: dict[str, bool] = {}
    with ThreadPoolExecutor(max_workers=15) as pool:
        for url, ok in pool.map(_check, urls):
            results[url] = ok
    return results


@st.cache_data(ttl=60, show_spinner=False)
def fetch_camera_image(url: str) -> bytes | None:
    """Download a live camera JPEG (cached 60 s). Returns None if the feed is not an image."""
    try:
        resp = requests.get(url, timeout=6)
        resp.raise_for_status()
        if "image/" not in str(resp.headers.get("Content-Type") or "").lower():
            return None
        return resp.content
    except Exception:
        return None


def load_camera_history(camera_id: str) -> pd.DataFrame:
    """Snapshots of this camera already stored by the Airflow DAG 04 (newest first)."""
    try:
        with get_db_engine().connect() as conn:
            res = conn.execute(
                text(
                    """
                    SELECT captured_at, cam_brightness_mean, cam_fog_visibility_score,
                           cam_road_clutter_score
                    FROM dw.camera_cv_features
                    WHERE camera_id = :cid
                    ORDER BY captured_at DESC
                    LIMIT 48
                    """
                ),
                {"cid": camera_id},
            )
            rows = res.mappings().all()
        return pd.DataFrame([dict(r) for r in rows])
    except Exception:
        return pd.DataFrame()


def list_evidently_reports() -> list[str]:
    """List available Evidently HTML report keys stored in MinIO (newest first)."""
    s3 = get_s3_client()
    resp = s3.list_objects_v2(Bucket=settings.minio_bucket_evidently)
    items = resp.get("Contents") or []
    html_items = [obj for obj in items if str(obj.get("Key", "")).endswith(".html")]
    html_items.sort(key=lambda o: o.get("LastModified"), reverse=True)
    return [str(obj["Key"]) for obj in html_items]


def download_evidently_report(key: str) -> str:
    """Download an Evidently HTML report from MinIO as a UTF-8 string."""
    s3 = get_s3_client()
    obj = s3.get_object(Bucket=settings.minio_bucket_evidently, Key=key)
    return obj["Body"].read().decode("utf-8")


# ==============================================================================
# Sidebar: Serving status & MLOps Platform Links
# ==============================================================================
with st.sidebar:
    st.title("🚦 Euskadi Traffic MLOps")
    st.caption(
        "Open Data Euskadi · scikit-learn · MLflow · Airflow · FastAPI · Evidently · Grafana"
    )

    ok_health, health_data = fetch_api_json("/health")
    if ok_health:
        if health_data.get("model_loaded"):
            version = health_data.get("model_version")
            alias = health_data.get("model_alias")
            st.success(f"API activa · Modelo v{version} (@{alias})")
        else:
            st.warning("API activa, pero aún no hay modelo @champion registrado en MLflow.")
    else:
        st.error(f"FastAPI no disponible: {health_data}")

    if st.button("🔄 Recargar modelo @champion", width="stretch"):
        ok_reload, reload_resp = fetch_api_json("/reload-model", method="POST")
        if ok_reload:
            st.success(f"Recargado v{reload_resp.get('model_version')}")
            st.rerun()
        else:
            st.error(f"Error al recargar: {reload_resp}")

    ok_info, model_info = fetch_api_json("/model-info")
    if ok_info and model_info.get("model_loaded"):
        metrics = model_info.get("metrics") or {}
        if metrics:
            st.subheader("Métricas del Champion")
            cols = st.columns(2)
            cols[0].metric("F1 Macro", f"{metrics.get('f1_macro', 0.0):.3f}")
            cols[1].metric("Bal. Acc.", f"{metrics.get('balanced_accuracy', 0.0):.3f}")
        if model_info.get("congestion_model_loaded"):
            c_ver = model_info.get("congestion_model_version")
            c_met = model_info.get("congestion_metrics") or {}
            st.caption(
                f"Modelo velocidad/congestión: v{c_ver} "
                f"(MAE {c_met.get('mae_kmh', 0.0):.1f} km/h · R² {c_met.get('r2', 0.0):.2f})"
            )

    st.divider()
    st.subheader("Herramientas del Stack")
    st.markdown(
        """
        - [FastAPI Swagger](http://localhost:8000/docs)
        - [MLflow Tracking & Registry](http://localhost:5000)
        - [Apache Airflow UI](http://localhost:8080)
        - [MinIO Console (Data Lake)](http://localhost:9001)
        - [Grafana (Monitorización)](http://localhost:3000/d/euskadi-traffic-mlops)
        """
    )

# ==============================================================================
# Main Tabs
# ==============================================================================
st.header("Predicción de Severidad de Incidencias de Tráfico en Euskadi")

with st.expander("📌 Estado del proyecto en una frase (léeme primero)", expanded=False):
    st.markdown(
        """
        - **En producción** está el modelo que mejor ha validado en datos que nunca vio
          (se ve en la barra lateral). Solo cambia si uno nuevo lo supera.
        - **El clima** (temperatura, lluvia, viento) **ya ayuda**: en una comparación justa sobre
          los mismos días mejora ligeramente las predicciones.
        - **Las cámaras y los aforos:** la pestaña **📷 Cámaras YOLO** usa un detector ligero de
          vehículos (`YOLOv8n` en CPU) y te deja hacer clic en cualquier cámara del mapa.
          La pestaña **🚦 Velocidad & Congestión** predice la velocidad real (km/h) en
          sensores activos y también enriquece el simulador de severidad.
        """
    )

with st.expander(
    "ℹ️ ¿Cómo se define la severidad BAJA / MEDIA / ALTA? (Criterio oficial de Trafikoa)"
):
    st.markdown(
        """
        La severidad predicha se basa en el campo oficial **`incidenceLevel`** publicado por el
        **Centro de Gestión de Tráfico de Euskadi (CGTE — Trafikoa)** siguiendo la escala oficial
        de colores de circulación (Trafikoa / DGT / DATEX II):

        - 🟢 **`BAJA`** (`Blanco` / `Verde` / `Abierto`): circulación fluida o aviso informativo sin
          retenciones ni restricciones relevantes.
        - 🟠 **`MEDIA`** (`Amarillo` / `Precaución` / `Cadenas`): circulación condicionada,
          retenciones puntuales, estrechamiento de carriles o restricciones parciales.
        - 🔴 **`ALTA`** (`Rojo` / `Negro` / `Cerrado`): circulación muy difícil, retenciones
          prolongadas, uso obligatorio de cadenas o **corte total** de la vía.

        *Nota:* En la sala de control, los operadores asignan el color combinando cámaras de
        tráfico, sensores de velocidad/aforo, partes de patrullas y meteorología; el modelo v1
        estima la severidad únicamente a partir de la ficha de la incidencia.

        **Fuentes oficiales:**
        - [Trafikoa (Gobierno Vasco)](https://www.trafikoa.eus)
        - [API Tráfico (Open Data Euskadi)](https://opendata.euskadi.eus/api-traffic/?api=traffic)
        - [Niveles DGT](https://www.dgt.es/conoce-el-estado-del-trafico/recomendaciones-de-trafico/)
        """
    )

tab_sim, tab_live, tab_cams, tab_cong, tab_obs = st.tabs(
    [
        "🎯 Simulador de Incidencia",
        "🗺️ Tráfico en Tiempo Real",
        "📷 Cámaras YOLO",
        "🚦 Velocidad & Congestión",
        "📊 Resumen MLOps & Drift",
    ]
)

with tab_sim:
    st.subheader("Introduce los datos de una incidencia para predecir su severidad")
    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)
        province = c1.selectbox("Provincia", ["BIZKAIA", "GIPUZKOA", "ARABA"])
        incidence_type = c2.selectbox(
            "Tipo de incidencia",
            [
                "Accidente",
                "Obras",
                "Seguridad vial",
                "Retención",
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
                "Caída de objetos",
                "Obstáculo en calzada",
                "Circulación intensa",
                "Nieve / Hielo",
                "Lluvia / Granizo",
                "Otros",
            ],
        )

        c4, c5, c6 = st.columns(3)
        road = c4.text_input("Carretera", value="A-8")
        city_town = c5.text_input("Municipio", value="Bilbao")
        direction = c6.text_input("Sentido", value="Irun")

        default_lat, default_lon = PROVINCE_COORDS[province]
        c7, c8, c9, c10 = st.columns(4)
        pk_start = c7.number_input(
            "PK Inicio", min_value=0.0, max_value=500.0, value=115.0, step=0.5
        )
        pk_end = c8.number_input("PK Fin", min_value=0.0, max_value=500.0, value=116.5, step=0.5)
        latitude = c9.number_input("Latitud", value=default_lat, format="%.5f")
        longitude = c10.number_input("Longitud", value=default_lon, format="%.5f")

        now = datetime.now()
        c11, c12, c13 = st.columns(3)
        hour = c11.slider("Hora del día", 0, 23, now.hour)
        day_of_week = c12.selectbox(
            "Día de la semana",
            options=list(range(7)),
            index=now.weekday(),
            format_func=lambda d: [
                "Lunes",
                "Martes",
                "Miércoles",
                "Jueves",
                "Viernes",
                "Sábado",
                "Domingo",
            ][d],
        )
        month = c13.slider("Mes", 1, 12, now.month)

        with st.expander("🌦️ Contexto Meteorológico y de Flujo (Opcional v2)"):
            use_manual_v2 = st.checkbox(
                "Sobrescribir contexto clima/flujo manualmente (si no, usa Feature Store)",
                value=False,
            )
            v2_c1, v2_c2, v2_c3, v2_c4, v2_c5 = st.columns(5)
            temp_c = v2_c1.number_input("Temp (°C)", value=11.0, step=0.5)
            precip_mm = v2_c2.number_input("Lluvia 1h (mm)", min_value=0.0, value=0.0, step=0.5)
            wind_gust_kmh = v2_c3.number_input(
                "Rachas viento (km/h)", min_value=0.0, value=15.0, step=5.0
            )
            flow_vehicles_15m = v2_c4.number_input(
                "Vehículos / 15m", min_value=0.0, value=120.0, step=10.0
            )
            flow_speed_avg = v2_c5.number_input(
                "Vel. media (km/h)", min_value=0.0, value=85.0, step=5.0
            )

        submitted = st.form_submit_button("Predecir severidad", type="primary", width="stretch")

    if submitted:
        payload = {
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
        if use_manual_v2:
            payload.update(
                {
                    "temp_c": temp_c,
                    "precip_mm": precip_mm,
                    "precip_3h_mm": precip_mm,
                    "wind_gust_kmh": wind_gust_kmh,
                    "flow_vehicles_15m": flow_vehicles_15m,
                    "flow_speed_avg": flow_speed_avg,
                    "enrich_from_feature_store": False,
                }
            )
        ok_pred, pred_resp = fetch_api_json("/predict", method="POST", payload=payload)
        if not ok_pred:
            st.error(f"Error en la predicción: {pred_resp}")
        else:
            sev = pred_resp["predicted_severity"]
            col_a, col_b, col_c = st.columns(3)
            col_a.metric("Severidad predicha", sev)
            col_b.metric("Confianza", f"{pred_resp['confidence'] * 100:.1f}%")
            col_c.metric("Latencia API", f"{pred_resp['latency_ms']:.1f} ms")

            probs = pred_resp.get("probabilities", {})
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
                st.plotly_chart(fig, width="stretch")

            cong_ctx = pred_resp.get("congestion_context")
            if cong_ctx:
                st.markdown(
                    "##### 🚦 Contexto combinado: velocidad y congestión en el sensor cercano"
                )
                cc1, cc2, cc3, cc4 = st.columns(4)
                cc1.metric(
                    "Velocidad estimada",
                    f"{cong_ctx.get('predicted_speed_kmh', 0):.1f} km/h",
                )
                cc2.metric(
                    "Flujo libre (p90)",
                    f"{cong_ctx.get('free_flow_speed_kmh', 0):.1f} km/h",
                )
                cc3.metric("Nivel congestión", str(cong_ctx.get("congestion_level", "-")))
                cc4.metric(
                    "Sensor más cercano",
                    str(cong_ctx.get("meter_id", "-")),
                    f"a {cong_ctx.get('distance_km', 0):.2f} km",
                    delta_color="off",
                )

with tab_live:
    st.subheader("Incidencias actuales en Open Data Euskadi puntuadas con el modelo en producción")
    max_pages = st.slider("Páginas a consultar de la API oficial (20 incidencias/página)", 1, 10, 5)
    if st.button("Consultar y puntuar incidencias en tiempo real", type="primary"):
        with st.spinner("Consultando Open Data Euskadi y llamando a FastAPI /predict/batch..."):
            try:
                client = EuskadiTrafficClient()
                live_items = client.fetch_current_incidences(max_pages=max_pages)
            except Exception as exc:
                st.error(f"Error consultando Open Data Euskadi: {exc}")
                live_items = []

            if live_items:
                batch_payload: list[dict[str, Any]] = []
                display_rows: list[dict[str, Any]] = []
                for item in live_items:
                    lat, lon = clean_coordinates(item.get("latitude"), item.get("longitude"))
                    prov = normalize_province(item.get("province"))
                    road_val = normalize_road(item.get("road"))
                    raw_level = item.get("incidenceLevel")
                    official_sev = normalize_severity_level(raw_level)
                    entry = {
                        "incidence_type": str(item.get("incidenceType") or "Otras incidencias"),
                        "cause": str(item.get("cause") or "Desconocida"),
                        "province": prov,
                        "road": road_val,
                        "city_town": item.get("cityTown"),
                        "direction": item.get("direction") or "DESCONOCIDO",
                        "latitude": None if pd.isna(lat) else lat,
                        "longitude": None if pd.isna(lon) else lon,
                        "pk_start": float(item["pkStart"]) if item.get("pkStart") else None,
                        "pk_end": float(item["pkEnd"]) if item.get("pkEnd") else None,
                        "start_date": item.get("startDate"),
                        "request_source": "streamlit_live",
                    }
                    batch_payload.append(entry)
                    display_rows.append(
                        {
                            "id": item.get("incidenceId"),
                            "fecha": item.get("startDate"),
                            "provincia": prov,
                            "carretera": road_val,
                            "municipio": item.get("cityTown"),
                            "tipo": entry["incidence_type"],
                            "causa": entry["cause"],
                            "nivel_oficial": raw_level or "Sin nivel",
                            "severidad_oficial": official_sev or "Sin etiqueta",
                            "lat": None if pd.isna(lat) else lat,
                            "lon": None if pd.isna(lon) else lon,
                        }
                    )

                ok_batch, batch_resp = fetch_api_json(
                    "/predict/batch",
                    method="POST",
                    payload={"incidences": batch_payload},
                )
                live_df = pd.DataFrame(display_rows)
                if ok_batch:
                    preds = batch_resp["predictions"]
                    live_df["severidad_predicha"] = [p["predicted_severity"] for p in preds]
                    live_df["confianza"] = [round(p["confidence"], 3) for p in preds]
                    live_df["coincide"] = live_df.apply(
                        lambda r: (
                            "— Sin etiqueta"
                            if r["severidad_oficial"] == "Sin etiqueta"
                            else (
                                "✅ Acierto"
                                if r["severidad_oficial"] == r["severidad_predicha"]
                                else "❌ Discrepancia"
                            )
                        ),
                        axis=1,
                    )
                    st.session_state["live_df"] = live_df
                    st.session_state["live_summary"] = (
                        f"Evaluadas {batch_resp['count']} incidencias "
                        f"en {batch_resp['total_latency_ms']:.1f} ms."
                    )
                else:
                    st.warning(f"No se pudieron puntuar contra FastAPI: {batch_resp}")
                    st.session_state["live_df"] = live_df
                    st.session_state["live_summary"] = None

    if "live_df" in st.session_state:
        if st.session_state.get("live_summary"):
            st.success(st.session_state["live_summary"])

        f_col1, f_col2 = st.columns(2)
        hide_routine = f_col1.checkbox(
            "Ocultar avisos rutinarios (Puertos de montaña y Vialidad invernal)",
            value=True,
        )
        only_labeled = f_col2.checkbox(
            "Mostrar solo registros con nivel oficial (Oficial vs Predicho)",
            value=False,
        )

        filtered_df = st.session_state["live_df"].copy()
        if hide_routine:
            filtered_df = filtered_df[~filtered_df["tipo"].isin(ROUTINE_TYPES)]

        labeled_df = filtered_df[filtered_df["severidad_oficial"] != "Sin etiqueta"]
        if only_labeled:
            filtered_df = labeled_df

        if "coincide" in filtered_df.columns:
            n_total = len(filtered_df)
            n_labeled = len(labeled_df)
            n_hits = int((labeled_df["coincide"] == "✅ Acierto").sum())
            hit_rate = f"{(n_hits / n_labeled) * 100:.1f}%" if n_labeled > 0 else "N/A"

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Incidencias visibles", n_total)
            m2.metric("Con nivel oficial", n_labeled)
            m3.metric("Aciertos exactos", n_hits)
            m4.metric("Acierto en vivo", hit_rate)

        geo_df = filtered_df.dropna(subset=["lat", "lon"])
        if not geo_df.empty and "severidad_predicha" in geo_df.columns:
            fig_map = px.scatter_map(
                geo_df,
                lat="lat",
                lon="lon",
                color="severidad_predicha",
                color_discrete_map=SEVERITY_COLORS,
                hover_name="carretera",
                hover_data=[
                    "provincia",
                    "municipio",
                    "tipo",
                    "causa",
                    "nivel_oficial",
                    "severidad_oficial",
                    "coincide",
                    "confianza",
                ],
                zoom=8.2,
                center={"lat": 43.05, "lon": -2.65},
                map_style="open-street-map",
                height=480,
                title="Mapa de incidencias activas en Euskadi",
            )
            fig_map.update_traces(marker={"size": 12})
            fig_map.update_layout(margin={"r": 0, "t": 40, "l": 0, "b": 0})
            st.plotly_chart(fig_map, width="stretch")
        else:
            st.info(
                "No hay incidencias con coordenadas GPS válidas para los filtros seleccionados."
            )

        display_cols = [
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
            if c in filtered_df.columns
        ]

        st.markdown("#### Listado filtrado")
        st.dataframe(filtered_df[display_cols], width="stretch", hide_index=True)

        if not only_labeled and not labeled_df.empty and "coincide" in labeled_df.columns:
            st.markdown("#### 🔍 Comparativa directa: Nivel Oficial vs Predicho")
            st.dataframe(labeled_df[display_cols], width="stretch", hide_index=True)

        if not geo_df.empty:
            st.markdown("#### 📷 Cámara de Tráfico Más Cercana (Open Data Euskadi + Visión CPU)")
            cams_df = get_cameras_catalog()
            if cams_df.empty:
                st.info("No se pudo cargar el catálogo de cámaras en este momento.")
            else:
                options = geo_df.reset_index(drop=True)
                selected_idx = st.selectbox(
                    "Selecciona una incidencia del mapa para inspeccionar la cámara más cercana",
                    options=list(options.index),
                    format_func=lambda i: (
                        f"{options.loc[i, 'carretera']} ({options.loc[i, 'provincia']}) · "
                        f"{options.loc[i, 'tipo']} — {options.loc[i, 'causa']}"
                    ),
                )
                sel = options.loc[selected_idx]
                candidates = find_nearest_cameras(
                    float(sel["lat"]),
                    float(sel["lon"]),
                    cams_df,
                    max_km=15.0,
                    require_image=True,
                    max_candidates=10,
                    prioritize_live_sources=True,
                )
                if not candidates:
                    st.info("No hay cámaras con imagen en directo a menos de 15 km de este punto.")
                else:
                    shown = False
                    for nearest in candidates:
                        img_url = str(nearest["url_image"])
                        try:
                            img_resp = requests.get(img_url, timeout=5)
                            img_resp.raise_for_status()
                            ctype = str(img_resp.headers.get("Content-Type") or "").lower()
                            if "image/" not in ctype:
                                continue
                            yolo_res = detect_vehicles(img_resp.content)
                            cv = extract_camera_cv_features(img_resp.content, use_yolo=False)
                            cam_name = nearest.get("camera_name") or nearest.get("camera_id")
                            cam_road = nearest.get("road") or "-"
                            dist_km = nearest.get("distance_km")
                            st.caption(
                                f"**{cam_name}** · Carretera `{cam_road}` · "
                                f"Distancia al incidente: **{dist_km:.2f} km**"
                            )
                            c_img, c_met = st.columns([2, 1])
                            if yolo_res.get("yolo_available") and yolo_res.get("detections"):
                                annotated_png = render_yolo_detections(
                                    img_resp.content, yolo_res["detections"]
                                )
                                c_img.image(
                                    annotated_png,
                                    caption=f"YOLOv8n · {img_url}",
                                    width="stretch",
                                )
                            else:
                                c_img.image(img_resp.content, caption=img_url, width="stretch")
                            c_met.metric(
                                "Vehículos (YOLO)",
                                f"{yolo_res.get('vehicle_count', 0)}",
                                str(yolo_res.get("traffic_level", "-")),
                                delta_color="off",
                            )
                            c_met.metric("Luminosidad", f"{cv['cam_brightness_mean']:.0f} / 255")
                            c_met.metric(
                                "Visibilidad / Niebla", f"{cv['cam_fog_visibility_score']:.2f}"
                            )
                            shown = True
                            break
                        except Exception:
                            continue
                    if not shown:
                        first_url = candidates[0].get("url_image")
                        st.warning(
                            f"Cámara localizada ({first_url}), pero sin imagen activa ahora."
                        )

with tab_cams:
    st.subheader("📷 Cámaras en directo y detección real de vehículos (YOLOv8n en CPU)")
    st.markdown(
        """
        Haz **clic en cualquier punto del mapa** o usa el desplegable para ver la cámara en directo.
        **YOLOv8n (ONNX)** detecta coches, camiones, autobuses y motos sobre la imagen real y
        reemplaza la vieja estimación por bordes de asfalto.
        """
    )

    cams_all = get_cameras_catalog()
    if cams_all.empty:
        st.warning("No se pudo cargar el catálogo de cámaras.")
    else:
        biz_cams = cams_all[
            (cams_all["source_id"].astype(str) == "2")
            & cams_all["url_image"].fillna("").astype(str).str.startswith("http")
        ].copy()
        biz_cams["camera_id"] = biz_cams["camera_id"].astype(str)
        biz_cams = biz_cams.sort_values(
            ["camera_name", "camera_id"], na_position="last"
        ).reset_index(drop=True)

        if biz_cams.empty:
            st.info("Ahora mismo no hay cámaras de Bizkaimove en el catálogo.")
        else:
            availability = probe_camera_urls(tuple(biz_cams["url_image"].astype(str).tolist()))
            biz_cams["is_live"] = (
                biz_cams["url_image"].astype(str).map(lambda u: bool(availability.get(u, False)))
            )
            n_live = int(biz_cams["is_live"].sum())

            ctrl_1, ctrl_2 = st.columns([3, 1])
            only_live = ctrl_1.checkbox(
                f"Mostrar solo cámaras con imagen activa ({n_live}/{len(biz_cams)})",
                value=True,
            )
            if ctrl_2.button("🔄 Recomprobar activas", width="stretch"):
                probe_camera_urls.clear()
                fetch_camera_image.clear()
                st.rerun()

            view_cams = biz_cams[biz_cams["is_live"]].copy() if only_live else biz_cams.copy()
            view_cams = view_cams.reset_index(drop=True)

            if view_cams.empty:
                st.warning("Ninguna cámara devolvió imagen activa en este instante.")
            else:
                view_cams["etiqueta"] = view_cams.apply(
                    lambda r: (
                        f"{'' if r['is_live'] else '[Sin imagen] '}"
                        f"{r.get('camera_name') or r['camera_id']} · {r.get('road') or '-'}"
                    ),
                    axis=1,
                )

                valid_ids = view_cams["camera_id"].tolist()
                if st.session_state.get("selected_cam_id") not in valid_ids:
                    st.session_state["selected_cam_id"] = valid_ids[0]

                cur_id = st.session_state["selected_cam_id"]
                view_cams["estado_mapa"] = view_cams.apply(
                    lambda r: (
                        "Seleccionada"
                        if r["camera_id"] == cur_id
                        else ("Activa" if r["is_live"] else "Sin imagen")
                    ),
                    axis=1,
                )

                map_col, pick_col = st.columns([3, 2])
                with map_col:
                    fig_cams = px.scatter_map(
                        view_cams,
                        lat="latitude",
                        lon="longitude",
                        hover_name="etiqueta",
                        color="estado_mapa",
                        color_discrete_map={
                            "Seleccionada": "#e74c3c",
                            "Activa": "#1f77b4",
                            "Sin imagen": "#95a5a6",
                        },
                        custom_data=["camera_id"],
                        zoom=9.2,
                        center={
                            "lat": float(view_cams["latitude"].mean()),
                            "lon": float(view_cams["longitude"].mean()),
                        },
                        map_style="open-street-map",
                        height=380,
                    )
                    fig_cams.update_traces(marker={"size": 12})
                    fig_cams.update_layout(
                        margin={"r": 0, "t": 0, "l": 0, "b": 0},
                        clickmode="event+select",
                    )
                    cam_event = st.plotly_chart(
                        fig_cams,
                        width="stretch",
                        on_select="rerun",
                        selection_mode="points",
                        key="live_cams_map",
                    )
                    pts = (
                        cam_event.selection.get("points", [])
                        if cam_event and getattr(cam_event, "selection", None)
                        else []
                    )
                    if pts:
                        pt = pts[0]
                        cdata = pt.get("customdata")
                        clicked_cid = (
                            str(cdata[0])
                            if cdata
                            else (
                                valid_ids[int(pt["point_index"])]
                                if pt.get("point_index") is not None
                                and int(pt["point_index"]) < len(valid_ids)
                                else None
                            )
                        )
                        if (
                            clicked_cid
                            and clicked_cid in valid_ids
                            and clicked_cid != st.session_state.get("_last_map_cam_id")
                        ):
                            st.session_state["_last_map_cam_id"] = clicked_cid
                            st.session_state["selected_cam_id"] = clicked_cid
                            st.rerun()

                with pick_col:
                    id_to_label = dict(
                        zip(view_cams["camera_id"], view_cams["etiqueta"], strict=False)
                    )
                    chosen_id = st.selectbox(
                        "Elige una cámara (o haz clic en el mapa)",
                        options=valid_ids,
                        index=valid_ids.index(st.session_state["selected_cam_id"]),
                        format_func=lambda cid: id_to_label.get(cid, cid),
                    )
                    if chosen_id != st.session_state["selected_cam_id"]:
                        st.session_state["selected_cam_id"] = chosen_id
                        st.rerun()

                    cam_sel = view_cams[view_cams["camera_id"] == chosen_id].iloc[0]
                    st.markdown(
                        f"**ID:** `{cam_sel['camera_id']}`  \n"
                        f"**Carretera:** {cam_sel.get('road') or '-'}  \n"
                        f"**Punto kilométrico:** {cam_sel.get('kilometer') or '-'}  \n"
                        f"**Provincia:** {cam_sel.get('province') or '-'}"
                    )
                    if st.button("🔄 Actualizar foto", key="refresh_cam_photo"):
                        fetch_camera_image.clear()
                        st.rerun()

                img_bytes = fetch_camera_image(str(cam_sel["url_image"]))
                if img_bytes is None:
                    st.warning("Esta cámara no devuelve imagen en este momento. Elige otra.")
                else:
                    yolo_res = detect_vehicles(img_bytes)
                    cv_feats = extract_camera_cv_features(img_bytes, use_yolo=False)
                    merged_feats = {
                        **cv_feats,
                        "cam_vehicle_count": yolo_res.get("vehicle_count", 0),
                    }
                    labels = describe_camera_features(merged_feats)

                    st.markdown("#### Foto en directo vs Detección de vehículos (YOLOv8n ONNX)")
                    i1, i2 = st.columns(2)
                    i1.image(img_bytes, caption="1. Foto real actual", width="stretch")
                    if yolo_res.get("yolo_available"):
                        boxed_png = render_yolo_detections(img_bytes, yolo_res["detections"])
                        i2.image(
                            boxed_png,
                            caption=(
                                f"2. YOLOv8n en CPU · {yolo_res['vehicle_count']} "
                                "vehículos detectados"
                            ),
                            width="stretch",
                        )
                    else:
                        i2.info("El modelo YOLOv8n no está disponible en este entorno.")

                    st.markdown("#### Resultado en palabras")
                    r1, r2, r3, r4 = st.columns(4)
                    breakdown = (
                        f"{yolo_res['cars']} coches · "
                        f"{yolo_res['heavy_vehicles']} pesados · "
                        f"{yolo_res['motorcycles']} motos"
                    )
                    r1.metric(
                        "🚗 Vehículos detectados",
                        f"{yolo_res['vehicle_count']} ({yolo_res['traffic_level']})",
                        breakdown,
                        delta_color="off",
                    )
                    r2.metric(
                        "💡 Luz",
                        labels["luz"],
                        f"{cv_feats['cam_brightness_mean']:.0f} / 255",
                        delta_color="off",
                    )
                    r3.metric(
                        "🌫️ Visibilidad",
                        labels["visibilidad"].split(" (")[0],
                        f"{cv_feats['cam_fog_visibility_score']:.2f} / 1",
                        delta_color="off",
                    )
                    r4.metric(
                        "📐 Resolución",
                        f"{cv_feats['image_width']}×{cv_feats['image_height']}",
                    )

                    with st.expander("¿Cómo funciona YOLOv8n y qué limitaciones tiene?"):
                        st.markdown(
                            """
                            - **Detección real:** `YOLOv8n` en formato ONNX (`onnxruntime` en CPU)
                              localiza únicamente **coches, motos, autobuses y camiones** (clases
                              COCO 2, 3, 5 y 7), ignorando líneas de carril, señales o árboles.
                            - **Visibilidad y luz:** se siguen midiendo con contraste/nitidez (Sobel
                              + Laplaciano) y brillo medio en la mitad inferior de la calzada.
                            - **Límite real:** las cámaras públicas son `512×288` px; de día acierta
                              con mucha precisión, mientras que de noche los vehículos muy lejanos
                              (solo dos faros pequeños) pueden quedar sin detectar.
                            """
                        )

                    history = load_camera_history(str(cam_sel["camera_id"]))
                    st.markdown("#### Historial guardado automáticamente (Airflow, cada hora)")
                    if history.empty:
                        st.caption(
                            "Esta cámara aún no tiene capturas guardadas. El DAG 04 guarda "
                            "15 cámaras por ejecución y va rotando."
                        )
                    else:
                        hist_plot = history.rename(
                            columns={
                                "captured_at": "Fecha",
                                "cam_fog_visibility_score": "Visibilidad",
                                "cam_road_clutter_score": "Ocupación",
                            }
                        )
                        st.caption(f"{len(history)} capturas guardadas para esta cámara.")
                        st.line_chart(hist_plot.set_index("Fecha")[["Visibilidad", "Ocupación"]])

with tab_cong:
    st.subheader("🚦 Predicción de Velocidad Media y Nivel de Congestión (Valor Agregado)")
    st.markdown(
        """
        Modelo de regresión independiente (`euskadi-traffic-congestion`) entrenado sobre lecturas
        reales de los sensores de tráfico de Open Data Euskadi (`/flows`) combinadas con clima.
        También enriquece automáticamente el simulador de severidad cuando hay un sensor a < 5 km.
        """
    )

    ok_meters, meters_data = fetch_api_json("/meters/active")
    if not ok_meters or not meters_data:
        st.info(
            "Aún no hay sensores activos entrenados en MLflow. Ejecuta en Airflow el DAG "
            "`05_train_congestion_model` para activar la predicción de velocidad."
        )
    else:
        meters_df = pd.DataFrame(meters_data).dropna(subset=["latitude", "longitude"]).copy()
        meters_df["etiqueta"] = (
            meters_df["meter_id"].astype(str)
            + " · "
            + meters_df["description"].fillna("-").astype(str)
        )
        meter_ids = meters_df["meter_id"].astype(str).tolist()
        if st.session_state.get("selected_meter_id") not in meter_ids:
            st.session_state["selected_meter_id"] = meter_ids[0]

        cur_mid = st.session_state["selected_meter_id"]
        meters_df["estado_mapa"] = meters_df["meter_id"].map(
            lambda m: "Seleccionado" if str(m) == cur_mid else "Sensor activo"
        )

        m_col1, m_col2 = st.columns([3, 2])
        with m_col1:
            fig_m = px.scatter_map(
                meters_df,
                lat="latitude",
                lon="longitude",
                hover_name="etiqueta",
                color="estado_mapa",
                color_discrete_map={"Seleccionado": "#e74c3c", "Sensor activo": "#2ecc71"},
                custom_data=["meter_id"],
                zoom=11.0,
                center={
                    "lat": float(meters_df["latitude"].mean()),
                    "lon": float(meters_df["longitude"].mean()),
                },
                map_style="open-street-map",
                height=340,
            )
            fig_m.update_traces(marker={"size": 12})
            fig_m.update_layout(margin={"r": 0, "t": 0, "l": 0, "b": 0}, clickmode="event+select")
            m_event = st.plotly_chart(
                fig_m,
                width="stretch",
                on_select="rerun",
                selection_mode="points",
                key="active_meters_map",
            )
            m_pts = (
                m_event.selection.get("points", [])
                if m_event and getattr(m_event, "selection", None)
                else []
            )
            if m_pts:
                pt = m_pts[0]
                cdata = pt.get("customdata")
                clicked_mid = (
                    str(cdata[0])
                    if cdata
                    else (
                        meter_ids[int(pt["point_index"])]
                        if pt.get("point_index") is not None
                        and int(pt["point_index"]) < len(meter_ids)
                        else None
                    )
                )
                if (
                    clicked_mid
                    and clicked_mid in meter_ids
                    and clicked_mid != st.session_state.get("_last_map_meter_id")
                ):
                    st.session_state["_last_map_meter_id"] = clicked_mid
                    st.session_state["selected_meter_id"] = clicked_mid
                    st.rerun()

        with m_col2:
            mid_to_label = dict(zip(meters_df["meter_id"], meters_df["etiqueta"], strict=False))
            chosen_mid = st.selectbox(
                "Sensor de tráfico (o haz clic en el mapa)",
                options=meter_ids,
                index=meter_ids.index(st.session_state["selected_meter_id"]),
                format_func=lambda mid: mid_to_label.get(mid, mid),
            )
            if chosen_mid != st.session_state["selected_meter_id"]:
                st.session_state["selected_meter_id"] = chosen_mid
                st.rerun()

            day_names = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]
            c_day = st.selectbox(
                "Día de la semana",
                options=list(range(7)),
                index=datetime.now().weekday(),
                format_func=lambda d: day_names[d],
                key="cong_day",
            )
            c_hour = st.slider("Hora a consultar", 0, 23, datetime.now().hour, key="cong_hour")
            wc1, wc2, wc3 = st.columns(3)
            c_temp = wc1.number_input("Temp (°C)", value=11.0, step=1.0, key="cong_temp")
            c_rain = wc2.number_input(
                "Lluvia (mm)", min_value=0.0, value=0.0, step=1.0, key="cong_rain"
            )
            c_wind = wc3.number_input(
                "Rachas (km/h)", min_value=0.0, value=20.0, step=5.0, key="cong_wind"
            )

        cong_payload = {
            "meter_id": chosen_mid,
            "hour": int(c_hour),
            "day_of_week": int(c_day),
            "temp_c": float(c_temp),
            "precip_mm": float(c_rain),
            "precip_3h_mm": float(c_rain * 2.0),
            "wind_gust_kmh": float(c_wind),
        }
        ok_day, day_resp = fetch_api_json(
            "/predict/congestion/day", method="POST", payload=cong_payload
        )
        if not ok_day:
            st.warning(f"No se pudo obtener predicción de velocidad: {day_resp}")
        else:
            hourly_df = pd.DataFrame(day_resp["hourly"])
            selected_row = hourly_df[hourly_df["hour"] == int(c_hour)].iloc[0]
            k1, k2, k3, k4 = st.columns(4)
            k1.metric(
                f"Velocidad estimada ({c_hour:02d}:00)",
                f"{selected_row['predicted_speed_kmh']:.1f} km/h",
            )
            k2.metric("Flujo libre (p90)", f"{selected_row['free_flow_speed_kmh']:.1f} km/h")
            k3.metric("Índice congestión", f"{selected_row['congestion_index'] * 100:.0f} %")
            k4.metric("Estado estimado", str(selected_row["congestion_level"]))

            fig_curve = px.line(
                hourly_df,
                x="hour",
                y="predicted_speed_kmh",
                markers=True,
                title=f"Velocidad prevista 24h — Sensor {chosen_mid} ({day_names[c_day]})",
                labels={"hour": "Hora del día", "predicted_speed_kmh": "Velocidad media (km/h)"},
            )
            fig_curve.add_hline(
                y=float(selected_row["free_flow_speed_kmh"]),
                line_dash="dash",
                line_color="#2ecc71",
                annotation_text="Flujo libre (p90)",
            )
            fig_curve.add_vline(
                x=int(c_hour),
                line_dash="dot",
                line_color="#e74c3c",
                annotation_text=f"{c_hour:02d}:00h",
            )
            st.plotly_chart(fig_curve, width="stretch")

with tab_obs:
    st.subheader("Estado reciente del Data Warehouse, Predicciones y Drift (Evidently)")
    try:
        engine = get_db_engine()
        with engine.connect() as conn:
            dw_count = (
                conn.execute(text("SELECT COUNT(*) FROM dw.traffic_incidences")).scalar() or 0
            )
            pred_count = (
                conn.execute(text("SELECT COUNT(*) FROM monitoring.prediction_logs")).scalar() or 0
            )
            avg_lat = (
                conn.execute(
                    text("SELECT COALESCE(AVG(latency_ms), 0) FROM monitoring.prediction_logs")
                ).scalar()
                or 0.0
            )
            drift_res = conn.execute(
                text(
                    """
                    SELECT run_at, reference_window, current_window, dataset_drift,
                           drift_share, n_drifted_columns, n_total_columns, report_s3_uri
                    FROM monitoring.drift_metrics
                    ORDER BY run_at DESC
                    LIMIT 10
                    """
                )
            )
            drift_df = pd.DataFrame([dict(r) for r in drift_res.mappings().all()])
            preds_res = conn.execute(
                text(
                    """
                    SELECT predicted_at, model_version, predicted_class, predicted_proba,
                           latency_ms, province, road, incidence_type, request_source
                    FROM monitoring.prediction_logs
                    ORDER BY predicted_at DESC
                    LIMIT 20
                    """
                )
            )
            recent_preds = pd.DataFrame([dict(r) for r in preds_res.mappings().all()])

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Incidencias en DW", f"{dw_count:,}")
        k2.metric("Predicciones registradas", f"{pred_count:,}")
        k3.metric("Latencia media API", f"{avg_lat:.1f} ms")
        latest_drift = (
            f"{drift_df.iloc[0]['drift_share'] * 100:.1f}%"
            if not drift_df.empty
            else "Sin ejecuciones"
        )
        k4.metric("Último Drift Share", latest_drift)

        st.markdown("#### Últimos análisis de Drift (Evidently)")
        if not drift_df.empty:
            st.dataframe(drift_df, width="stretch", hide_index=True)
        else:
            st.info(
                "Ejecuta el DAG `03_monitor_data_drift` en Airflow para generar el primer reporte."
            )

        st.markdown("#### Reportes HTML interactivos de Evidently (desde MinIO)")
        try:
            report_keys = list_evidently_reports()
            if report_keys:
                selected_report = st.selectbox("Selecciona un reporte de Evidently", report_keys)
                html_content = download_evidently_report(selected_report)
                col_dl, col_view = st.columns([1, 3])
                col_dl.download_button(
                    label="⬇️ Descargar HTML",
                    data=html_content,
                    file_name=selected_report,
                    mime="text/html",
                    width="stretch",
                )
                show_inline = col_view.checkbox(
                    "Mostrar reporte interactivo aquí debajo", value=True
                )
                if show_inline:
                    components.html(html_content, height=850, scrolling=True)
            else:
                st.info("No hay reportes HTML aún en el bucket `evidently-reports` de MinIO.")
        except Exception as minio_exc:
            st.warning(f"No se pudieron cargar los reportes HTML desde MinIO: {minio_exc}")

        st.markdown("#### Últimas predicciones servidas por FastAPI")
        if not recent_preds.empty:
            st.dataframe(recent_preds, width="stretch", hide_index=True)
        else:
            st.info("Aún no se han registrado predicciones.")
    except Exception as exc:
        st.warning(f"No se pudo consultar PostgreSQL: {exc}")
