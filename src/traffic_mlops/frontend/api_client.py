"""Minimal client helpers for FastAPI, Open Data Euskadi, PostgreSQL, and MinIO."""

from __future__ import annotations

import json
from datetime import date
from typing import Any

import boto3
import pandas as pd
import requests
import streamlit as st
from sqlalchemy import create_engine, text

from traffic_mlops.config import get_settings
from traffic_mlops.features.preprocessing import (
    clean_coordinates,
    normalize_incidence_type,
    normalize_province,
    normalize_road,
    normalize_severity_level,
)
from traffic_mlops.ingestion.api_client import EuskadiTrafficClient

settings = get_settings()
API_URL = settings.api_base_url.rstrip("/")
VISION_API_URL = settings.vision_api_url.rstrip("/")
ROUTINE_OOD_TYPES = {"Puertos de montaña", "Vialidad invernal tramos"}
BATCH_CHUNK_SIZE = 200


def get_service_links() -> list[tuple[str, str, str]]:
    """Return ordered (label, port_badge, url) tuples configured for browser navigation."""
    return [
        ("MLflow Registry", ":5000", settings.public_mlflow_url),
        ("Apache Airflow", ":8080", settings.public_airflow_url),
        ("FastAPI Swagger", ":8000", settings.public_api_docs_url),
        ("Vision API YOLO", ":8001", settings.public_vision_docs_url),
        (
            "Grafana Drift",
            ":3000",
            f"{settings.public_grafana_url.rstrip('/')}/d/euskadi-traffic-mlops",
        ),
        ("MinIO Console", ":9001", settings.public_minio_url),
    ]


def _call_json_service(
    base_url: str,
    path: str,
    method: str = "GET",
    payload: Any = None,
    timeout: int = 20,
    headers: dict[str, str] | None = None,
) -> tuple[bool, Any]:
    url = f"{base_url}{path}"
    try:
        if method == "POST":
            resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
        else:
            resp = requests.get(url, headers=headers, timeout=timeout)
        if resp.ok:
            return True, resp.json()
        return False, resp.json().get("detail", resp.text)
    except Exception as exc:
        return False, str(exc)


def call_api(
    path: str,
    method: str = "GET",
    payload: Any = None,
    timeout: int = 20,
    headers: dict[str, str] | None = None,
) -> tuple[bool, Any]:
    return _call_json_service(
        API_URL, path, method=method, payload=payload, timeout=timeout, headers=headers
    )


def call_vision_api(path: str, timeout: int = 20) -> tuple[bool, Any]:
    return _call_json_service(VISION_API_URL, path, method="GET", timeout=timeout)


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


@st.cache_data(ttl=120, show_spinner=False)
def fetch_and_score_live_incidences(max_pages: int = 35) -> tuple[pd.DataFrame, str | None]:
    """Fetch today's Open Data Euskadi incidences and score in-domain items in chunks."""
    client = EuskadiTrafficClient()
    try:
        raw_items = client.fetch_incidences_by_date(date.today(), max_pages=max_pages)
        if not raw_items:
            raw_items = client.fetch_current_incidences(max_pages=min(max_pages, 10))
    except Exception as exc:
        return pd.DataFrame(), f"Error consultando Open Data Euskadi: {exc}"

    seen_ids: set[str] = set()
    deduped_items: list[dict[str, Any]] = []
    for item in raw_items:
        inc_id = str(item.get("incidenceId") or "").strip()
        if inc_id and inc_id in seen_ids:
            continue
        if inc_id:
            seen_ids.add(inc_id)
        deduped_items.append(item)
    raw_items = deduped_items

    if not raw_items:
        return pd.DataFrame(), None

    batch_payload: list[dict[str, Any]] = []
    display_rows: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_items):
        lat, lon = clean_coordinates(item.get("latitude"), item.get("longitude"))
        prov = normalize_province(item.get("province"))
        road_val = normalize_road(item.get("road"))
        raw_level = item.get("incidenceLevel")
        official_sev = normalize_severity_level(raw_level)
        pk_val = item.get("pkStart")
        inc_id = str(item.get("incidenceId") or idx)
        inc_type = normalize_incidence_type(item.get("incidenceType"))
        api_item = {
            "incidence_type": inc_type,
            "cause": str(item.get("cause") or "Desconocida"),
            "province": prov,
            "road": road_val,
            "city_town": item.get("cityTown"),
            "direction": item.get("direction") or "DESCONOCIDO",
            "latitude": None if pd.isna(lat) else float(lat),
            "longitude": None if pd.isna(lon) else float(lon),
            "pk_start": float(pk_val) if pk_val else None,
            "pk_end": float(item["pkEnd"]) if item.get("pkEnd") else None,
            "start_date": item.get("startDate"),
            "request_source": "streamlit_live",
            "include_explanation": False,
        }
        batch_payload.append(api_item)
        display_rows.append(
            {
                "incidence_id": inc_id,
                "inc_key": f"{inc_id}_{idx}_{road_val}_{prov}",
                "Fecha": str(item.get("startDate") or "")[:16],
                "Provincia": prov,
                "Carretera": road_val,
                "Municipio": item.get("cityTown") or "-",
                "Sentido": item.get("direction") or "-",
                "PK": str(pk_val) if pk_val not in (None, "") else "-",
                "Tipo": inc_type,
                "Causa": str(item.get("cause") or "-"),
                "Nivel oficial": str(raw_level or "Sin etiqueta"),
                "Oficial": official_sev,
                "lat": None if pd.isna(lat) else float(lat),
                "lon": None if pd.isna(lon) else float(lon),
                "payload_json": json.dumps(api_item, sort_keys=True),
            }
        )

    in_domain_indices: list[int] = []
    for idx, row in enumerate(display_rows):
        if row["Tipo"] in ROUTINE_OOD_TYPES:
            row["Prediccion"] = "RUTINARIO"
            row["Confianza (%)"] = 0.0
            row["prob_baja"] = 0.0
            row["prob_media"] = 0.0
            row["prob_alta"] = 0.0
            row["Estado"] = "Fuera del modelo"
        else:
            in_domain_indices.append(idx)

    for start in range(0, len(in_domain_indices), BATCH_CHUNK_SIZE):
        chunk_idx = in_domain_indices[start : start + BATCH_CHUNK_SIZE]
        chunk_payload = [batch_payload[i] for i in chunk_idx]
        ok_batch, batch_resp = call_api(
            "/predict/batch",
            method="POST",
            payload={"incidences": chunk_payload},
            timeout=30,
        )
        if not ok_batch:
            return pd.DataFrame(), f"Error puntuando con FastAPI: {batch_resp}"

        preds = batch_resp.get("predictions", [])
        for row_idx, pred in zip(chunk_idx, preds, strict=False):
            row = display_rows[row_idx]
            probs = pred.get("probabilities") or {}
            row["Prediccion"] = pred.get("predicted_severity")
            row["Confianza (%)"] = round(float(pred.get("confidence", 0.0)) * 100, 1)
            row["prob_baja"] = round(float(probs.get("BAJA", 0.0)) * 100, 1)
            row["prob_media"] = round(float(probs.get("MEDIA", 0.0)) * 100, 1)
            row["prob_alta"] = round(float(probs.get("ALTA", 0.0)) * 100, 1)
            if row["Oficial"] is None:
                row["Estado"] = "Sin etiqueta"
            elif row["Oficial"] == row["Prediccion"]:
                row["Estado"] = "Coincide"
            else:
                row["Estado"] = "Difiere"

    return pd.DataFrame(display_rows), None


@st.cache_data(ttl=120, show_spinner=False)
def fetch_incidence_explanation(
    inc_key: str,
    payload_json: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch local XAI factors and effective context for a selected incidence on demand."""
    _ = inc_key
    try:
        payload = json.loads(payload_json)
    except Exception:
        return [], {}
    payload["include_explanation"] = True
    payload["request_source"] = "streamlit_inspector"
    ok, resp = call_api("/predict", method="POST", payload=payload, timeout=15)
    if not ok or not isinstance(resp, dict):
        return [], {}
    return list(resp.get("explanation") or []), dict(resp.get("context_applied") or {})


@st.cache_data(ttl=90, show_spinner=False)
def fetch_nearest_camera_analysis(lat: float, lon: float, max_km: float = 3.0) -> tuple[bool, Any]:
    """Query the decoupled Vision/YOLO API for the closest active CCTV camera."""
    path = f"/nearest-analyze?lat={lat:.5f}&lon={lon:.5f}&max_km={max_km:.1f}&include_images=true"
    return call_vision_api(path, timeout=20)


@st.cache_data(ttl=600, show_spinner=False)
def fetch_active_cameras() -> pd.DataFrame:
    """Fetch verified live Euskadi cameras catalog from vision-api."""
    ok, data = call_vision_api("/cameras/active", timeout=15)
    if not ok or not isinstance(data, dict):
        return pd.DataFrame()
    cams = data.get("cameras") or []
    return pd.DataFrame(cams) if cams else pd.DataFrame()


@st.cache_data(ttl=90, show_spinner=False)
def fetch_camera_analysis_by_id(camera_id: str) -> tuple[bool, Any]:
    """Analyze one specific camera selected directly on the map."""
    return call_vision_api(f"/cameras/{camera_id}/analyze?include_images=true", timeout=20)


@st.cache_data(ttl=180, show_spinner=False)
def load_incidence_snapshot(incidence_id: str) -> dict[str, Any] | None:
    """Return archived first-seen (t0) snapshot metadata for an incidence if captured."""
    clean_id = str(incidence_id or "").strip()
    if not clean_id:
        return None
    try:
        with get_db_engine().connect() as conn:
            row = (
                conn.execute(
                    text(
                        """
                        SELECT incidence_id, captured_at, camera_id, camera_name,
                               distance_km, vehicle_count, cars, heavy_vehicles,
                               traffic_label, light_label, visibility_label,
                               original_s3_uri, annotated_s3_uri, road, province
                        FROM dw.incidence_snapshots
                        WHERE incidence_id = :id AND status = 'captured'
                        """
                    ),
                    {"id": clean_id},
                )
                .mappings()
                .first()
            )
        return dict(row) if row else None
    except Exception:
        return None


@st.cache_data(ttl=300, show_spinner=False)
def download_s3_image_bytes(s3_uri: str | None) -> bytes | None:
    """Read raw JPEG bytes from an s3://bucket/key URI in MinIO."""
    if not s3_uri or not str(s3_uri).startswith("s3://"):
        return None
    without_scheme = str(s3_uri)[5:]
    bucket, _, key = without_scheme.partition("/")
    if not bucket or not key:
        return None
    try:
        obj = get_s3_client().get_object(Bucket=bucket, Key=key)
        return obj["Body"].read()
    except Exception:
        return None


@st.cache_data(ttl=120, show_spinner=False)
def fetch_live_datex2_records() -> list[dict[str, Any]]:
    """Fetch live Basque Government (DT-GV) DATEX II records from NAP DGT."""
    try:
        from traffic_mlops.ingestion.datex2_client import fetch_live_datex2_situations

        return fetch_live_datex2_situations(url=settings.datex2_dtgv_url, timeout=12)
    except Exception:
        return []


_OSM_CACHE: dict[str, Any] = {"index": None, "checked_at": 0.0}


def get_osm_road_index():
    """Load cached offline Basque Country OpenStreetMap road geometry index."""
    import time

    now = time.monotonic()
    if _OSM_CACHE["index"] is None and (now - float(_OSM_CACHE["checked_at"])) >= 60.0:
        from traffic_mlops.ingestion.osm_loader import OSMRoadIndex

        _OSM_CACHE["index"] = OSMRoadIndex.from_engine(get_db_engine())
        _OSM_CACHE["checked_at"] = now
    return _OSM_CACHE["index"]


def load_recent_snapshots(limit: int = 8) -> pd.DataFrame:
    """Load latest automatic first-seen (t0) snapshot checks for UI visibility."""
    try:
        with get_db_engine().connect() as conn:
            res = conn.execute(
                text(
                    """
                    SELECT captured_at,
                           incidence_id AS id,
                           incidence_type AS tipo,
                           road AS carretera,
                           province AS provincia,
                           status AS estado,
                           COALESCE(camera_name, '-') AS camara,
                           vehicle_count AS vehiculos_t0,
                           CASE WHEN notified_at IS NOT NULL THEN 'Sí' ELSE 'No' END AS notificado
                    FROM dw.incidence_snapshots
                    ORDER BY captured_at DESC
                    LIMIT :lim
                    """
                ),
                {"lim": int(limit)},
            )
            df = pd.DataFrame([dict(r) for r in res.mappings().all()])
        if df.empty:
            return df
        ts_local = pd.to_datetime(df["captured_at"], errors="coerce", utc=True).dt.tz_convert(
            "Europe/Madrid"
        )
        df.insert(0, "captura_local", ts_local.dt.strftime("%Y-%m-%d %H:%M"))
        return df.drop(columns=["captured_at"])
    except Exception:
        return pd.DataFrame()


def load_monitoring_snapshot() -> dict[str, Any]:
    """Load warehouse counts, prediction latency stats, and drift runs from PostgreSQL."""
    with get_db_engine().connect() as conn:
        counts_res = conn.execute(
            text(
                """
                SELECT 'dw.traffic_incidences' AS tabla, COUNT(*) AS filas
                FROM dw.traffic_incidences
                UNION ALL SELECT 'dw.weather_observations', COUNT(*) FROM dw.weather_observations
                UNION ALL SELECT 'monitoring.prediction_logs', COUNT(*)
                FROM monitoring.prediction_logs
                UNION ALL SELECT 'monitoring.drift_metrics', COUNT(*) FROM monitoring.drift_metrics
                """
            )
        )
        counts_rows = [dict(r) for r in counts_res.mappings().all()]
        for extra_table, query_sql in (
            (
                "dw.incidence_snapshots",
                "SELECT COUNT(*) FROM dw.incidence_snapshots WHERE status = 'captured'",
            ),
            ("dw.osm_road_segments", "SELECT COUNT(*) FROM dw.osm_road_segments"),
            ("dw.datex2_situations", "SELECT COUNT(*) FROM dw.datex2_situations"),
        ):
            try:
                cnt = int(conn.execute(text(query_sql)).scalar() or 0)
                counts_rows.append({"tabla": extra_table, "filas": cnt})
            except Exception:
                pass
        counts_df = pd.DataFrame(counts_rows)

        avg_lat = float(
            conn.execute(
                text("SELECT COALESCE(AVG(latency_ms), 0) FROM monitoring.prediction_logs")
            ).scalar()
            or 0.0
        )

        drift_res = conn.execute(
            text(
                """
                SELECT TO_CHAR(run_at AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI') AS fecha_utc,
                       reference_window || ' / ' || current_window AS comparativa,
                       dataset_drift AS drift,
                       ROUND((drift_share * 100)::numeric, 1) AS drift_pct,
                       n_drifted_columns || '/' || n_total_columns AS columnas,
                       ROUND(prediction_drift::numeric, 3) AS drift_pred
                FROM monitoring.drift_metrics
                ORDER BY run_at DESC
                LIMIT 8
                """
            )
        )
        drift_df = pd.DataFrame([dict(r) for r in drift_res.mappings().all()])

    return {"counts": counts_df, "avg_latency_ms": avg_lat, "drift": drift_df}


def list_evidently_reports() -> list[str]:
    resp = get_s3_client().list_objects_v2(Bucket=settings.minio_bucket_evidently)
    items = [o for o in (resp.get("Contents") or []) if str(o.get("Key", "")).endswith(".html")]
    items.sort(key=lambda o: o.get("LastModified"), reverse=True)
    return [str(o["Key"]) for o in items]


def download_evidently_report(key: str) -> str:
    obj = get_s3_client().get_object(Bucket=settings.minio_bucket_evidently, Key=key)
    return obj["Body"].read().decode("utf-8")
