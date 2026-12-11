"""FastAPI, Open Data Euskadi, PostgreSQL, and MinIO client helpers for Streamlit."""

from __future__ import annotations

import base64
from typing import Any

import boto3
import pandas as pd
import requests
import streamlit as st
from sqlalchemy import create_engine, text

from traffic_mlops.config import get_settings
from traffic_mlops.features.preprocessing import (
    clean_coordinates,
    normalize_province,
    normalize_road,
    normalize_severity_level,
)
from traffic_mlops.ingestion.api_client import EuskadiTrafficClient

settings = get_settings()
API_URL = settings.api_base_url.rstrip("/")


def call_api(
    path: str,
    method: str = "GET",
    payload: Any = None,
    params: dict[str, Any] | None = None,
    timeout: int = 20,
) -> tuple[bool, Any]:
    url = f"{API_URL}{path}"
    try:
        if method == "POST":
            resp = requests.post(url, json=payload, params=params, timeout=timeout)
        else:
            resp = requests.get(url, params=params, timeout=timeout)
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


@st.cache_data(ttl=120, show_spinner=False)
def get_live_cameras(only_active: bool = True) -> list[dict[str, Any]]:
    ok, data = call_api(
        "/cameras/live",
        params={"only_active": str(only_active).lower()},
        timeout=15,
    )
    return data if ok and isinstance(data, list) else []


@st.cache_data(ttl=180, show_spinner=False)
def get_active_meters() -> list[dict[str, Any]]:
    ok, data = call_api("/meters/active", timeout=10)
    return data if ok and isinstance(data, list) else []


@st.cache_data(ttl=45, show_spinner=False)
def analyze_camera(camera_id: str) -> tuple[bool, Any]:
    return call_api(
        f"/cameras/{camera_id}/analyze",
        params={"include_images": "true"},
        timeout=15,
    )


def decode_b64_image(b64_str: str | None) -> bytes | None:
    if not b64_str:
        return None
    try:
        return base64.b64decode(b64_str)
    except Exception:
        return None


def fetch_and_score_live_incidences(max_pages: int = 4) -> tuple[pd.DataFrame, str | None]:
    """Fetch current Open Data Euskadi incidences and score them via FastAPI batch."""
    try:
        raw_items = EuskadiTrafficClient().fetch_current_incidences(max_pages=max_pages)
    except Exception as exc:
        return pd.DataFrame(), f"Error consultando Open Data Euskadi: {exc}"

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
        inc_id = str(item.get("incidenceId") or f"live_{idx}")
        batch_payload.append(
            {
                "incidence_type": str(item.get("incidenceType") or "Otras incidencias"),
                "cause": str(item.get("cause") or "Desconocida"),
                "province": prov,
                "road": road_val,
                "city_town": item.get("cityTown"),
                "direction": item.get("direction") or "DESCONOCIDO",
                "latitude": None if pd.isna(lat) else float(lat),
                "longitude": None if pd.isna(lon) else float(lon),
                "pk_start": float(item["pkStart"]) if item.get("pkStart") else None,
                "pk_end": float(item["pkEnd"]) if item.get("pkEnd") else None,
                "start_date": item.get("startDate"),
                "request_source": "streamlit_live",
            }
        )
        display_rows.append(
            {
                "incidence_id": inc_id,
                "fecha": str(item.get("startDate") or "")[:16],
                "provincia": prov,
                "carretera": road_val,
                "municipio": item.get("cityTown") or "-",
                "tipo": str(item.get("incidenceType") or "Otras"),
                "causa": str(item.get("cause") or "-"),
                "nivel_oficial": str(raw_level or "Sin etiqueta"),
                "severidad_oficial": official_sev,
                "lat": None if pd.isna(lat) else float(lat),
                "lon": None if pd.isna(lon) else float(lon),
            }
        )

    ok_batch, batch_resp = call_api(
        "/predict/batch",
        method="POST",
        payload={"incidences": batch_payload},
        timeout=30,
    )
    if not ok_batch:
        return pd.DataFrame(), f"Error puntuando con FastAPI: {batch_resp}"

    preds = batch_resp.get("predictions", [])
    for row, pred in zip(display_rows, preds, strict=False):
        row["severidad_predicha"] = pred.get("predicted_severity")
        row["confianza"] = round(float(pred.get("confidence", 0.0)) * 100, 1)
        row["congestion_context"] = pred.get("congestion_context")
        if row["severidad_oficial"] is not None:
            row["coincide"] = (
                "✅" if row["severidad_oficial"] == row["severidad_predicha"] else "❌"
            )
        else:
            row["coincide"] = "—"

    return pd.DataFrame(display_rows), None


def load_camera_history(camera_id: str) -> pd.DataFrame:
    """Query recent Airflow camera CV history from PostgreSQL."""
    try:
        with get_db_engine().connect() as conn:
            res = conn.execute(
                text(
                    """
                    SELECT captured_at, cam_brightness_mean, cam_fog_visibility_score,
                           COALESCE(cam_vehicle_count, ROUND(cam_road_clutter_score * 15))
                               AS vehicle_count
                    FROM dw.camera_cv_features
                    WHERE camera_id = :cid
                    ORDER BY captured_at DESC
                    LIMIT 48
                    """
                ),
                {"cid": str(camera_id)},
            )
            rows = res.mappings().all()
        return pd.DataFrame([dict(r) for r in rows])
    except Exception:
        return pd.DataFrame()


def list_evidently_reports() -> list[str]:
    resp = get_s3_client().list_objects_v2(Bucket=settings.minio_bucket_evidently)
    items = [o for o in (resp.get("Contents") or []) if str(o.get("Key", "")).endswith(".html")]
    items.sort(key=lambda o: o.get("LastModified"), reverse=True)
    return [str(o["Key"]) for o in items]


def download_evidently_report(key: str) -> str:
    obj = get_s3_client().get_object(Bucket=settings.minio_bucket_evidently, Key=key)
    return obj["Body"].read().decode("utf-8")
