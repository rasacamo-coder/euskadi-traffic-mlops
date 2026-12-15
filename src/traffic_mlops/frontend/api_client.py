"""Client helpers for FastAPI, Open Data Euskadi, Vision API, PostgreSQL, and MinIO."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from typing import Any

import boto3
import numpy as np
import pandas as pd
import requests
import streamlit as st
from sqlalchemy import bindparam, create_engine, text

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
_MIN_VALID_JPEG_BYTES = 10000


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
def load_valid_snapshots_map() -> dict[str, dict[str, Any]]:
    """Load captured t0 snapshots from PostgreSQL, filtering out <10 KB placeholder images."""
    try:
        with get_db_engine().connect() as conn:
            rows = (
                conn.execute(
                    text(
                        """
                        SELECT incidence_id, captured_at, incidence_start, incidence_type,
                               camera_id, camera_name, distance_km, vehicle_count, cars,
                               heavy_vehicles, traffic_label, light_label, visibility_label,
                               original_s3_uri, annotated_s3_uri, road, province
                        FROM dw.incidence_snapshots
                        WHERE status = 'captured'
                        ORDER BY captured_at DESC
                        """
                    )
                )
                .mappings()
                .all()
            )
    except Exception:
        return {}

    s3 = None
    try:
        s3 = get_s3_client()
    except Exception:
        s3 = None

    valid_map: dict[str, dict[str, Any]] = {}
    for row in rows:
        item = dict(row)
        inc_id = str(item.get("incidence_id") or "").strip()
        if not inc_id:
            continue
        uri = str(item.get("original_s3_uri") or item.get("annotated_s3_uri") or "")
        if s3 is not None and uri.startswith("s3://"):
            bucket, _, key = uri[5:].partition("/")
            if bucket and key:
                try:
                    head = s3.head_object(Bucket=bucket, Key=key)
                    if int(head.get("ContentLength") or 0) < _MIN_VALID_JPEG_BYTES:
                        continue
                except Exception:
                    pass
        valid_map[inc_id] = item
    return valid_map


def _recover_recent_captured_incidences(
    missing_ids: list[str],
) -> list[dict[str, Any]]:
    """Fetch recent captured incidences from dw.traffic_incidences if absent from live feed."""
    if not missing_ids:
        return []
    try:
        stmt = text(
            """
            SELECT incidence_id, incidence_type, province, cause, city_town,
                   start_date, pk_start, pk_end, direction, road,
                   latitude, longitude, incidence_level
            FROM dw.traffic_incidences
            WHERE incidence_id IN :ids
            """
        ).bindparams(bindparam("ids", expanding=True))
        with get_db_engine().connect() as conn:
            rows = conn.execute(stmt, {"ids": missing_ids}).mappings().all()
    except Exception:
        return []

    recovered: list[dict[str, Any]] = []
    for r in rows:
        sd = r.get("start_date")
        recovered.append(
            {
                "incidenceId": r.get("incidence_id"),
                "incidenceType": r.get("incidence_type"),
                "province": r.get("province"),
                "cause": r.get("cause"),
                "cityTown": r.get("city_town"),
                "startDate": sd.isoformat() if hasattr(sd, "isoformat") else sd,
                "pkStart": r.get("pk_start"),
                "pkEnd": r.get("pk_end"),
                "direction": r.get("direction"),
                "road": r.get("road"),
                "latitude": r.get("latitude"),
                "longitude": r.get("longitude"),
                "incidenceLevel": r.get("incidence_level"),
            }
        )
    return recovered


def _attach_camera_and_snapshot_evidence(
    df: pd.DataFrame,
    cams_df: pd.DataFrame,
    snaps_map: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Enrich live dataframe with nearest active camera distance, t0 snapshot info, and priority."""
    if df.empty:
        return df

    out = df.copy()
    n = len(out)
    nearest_km: list[float | None] = [None] * n
    nearest_name: list[str | None] = [None] * n

    if (
        not cams_df.empty
        and "latitude" in cams_df.columns
        and "longitude" in cams_df.columns
        and "lat" in out.columns
        and "lon" in out.columns
    ):
        valid_mask = out["lat"].notna() & out["lon"].notna()
        if valid_mask.any():
            cam_lats = np.radians(cams_df["latitude"].to_numpy(dtype=float))
            cam_lons = np.radians(cams_df["longitude"].to_numpy(dtype=float))
            cam_names = cams_df["camera_name"].astype(str).tolist()

            inc_lats = np.radians(out.loc[valid_mask, "lat"].to_numpy(dtype=float))[:, None]
            inc_lons = np.radians(out.loc[valid_mask, "lon"].to_numpy(dtype=float))[:, None]
            dlat = cam_lats[None, :] - inc_lats
            dlon = cam_lons[None, :] - inc_lons
            a = (
                np.sin(dlat / 2.0) ** 2
                + np.cos(inc_lats) * np.cos(cam_lats[None, :]) * np.sin(dlon / 2.0) ** 2
            )
            dists_km = 6371.0 * 2.0 * np.arcsin(np.clip(np.sqrt(a), 0.0, 1.0))
            min_idx = np.argmin(dists_km, axis=1)
            min_dists = dists_km[np.arange(len(min_idx)), min_idx]

            valid_positions = np.flatnonzero(valid_mask.to_numpy())
            for pos, c_idx, dist_v in zip(valid_positions, min_idx, min_dists, strict=False):
                nearest_km[pos] = round(float(dist_v), 2)
                nearest_name[pos] = cam_names[int(c_idx)]

    has_t0_col: list[bool] = []
    t0_veh_col: list[int] = []
    t0_cam_col: list[str] = []
    t0_dist_col: list[float | None] = []
    t0_ann_col: list[str | None] = []
    t0_orig_col: list[str | None] = []
    has_cam_col: list[bool] = []
    ev_label_col: list[str] = []

    for idx, iid in enumerate(out["incidence_id"].astype(str).tolist()):
        snap = snaps_map.get(iid)
        n_km = nearest_km[idx]
        if snap is not None:
            veh_n = int(snap.get("vehicle_count") or 0)
            has_t0_col.append(True)
            t0_veh_col.append(veh_n)
            t0_cam_col.append(str(snap.get("camera_name") or snap.get("camera_id") or "-"))
            t0_dist_col.append(
                round(float(snap["distance_km"]), 2)
                if snap.get("distance_km") is not None
                else n_km
            )
            t0_ann_col.append(snap.get("annotated_s3_uri"))
            t0_orig_col.append(snap.get("original_s3_uri"))
            has_cam_col.append(True)
            ev_label_col.append(f"Foto t0 ({veh_n} veh)" if veh_n > 0 else "Foto inicial t0")
        else:
            has_t0_col.append(False)
            t0_veh_col.append(-1)
            t0_cam_col.append(str(nearest_name[idx] or ""))
            t0_dist_col.append(n_km)
            t0_ann_col.append(None)
            t0_orig_col.append(None)
            within_cam = n_km is not None and n_km <= 3.0
            has_cam_col.append(within_cam)
            if within_cam and n_km is not None:
                ev_label_col.append(f"Cámara a {n_km:.1f} km")
            else:
                ev_label_col.append("Sin cámara (<3 km)")

    out["nearest_cam_km"] = nearest_km
    out["nearest_cam_name"] = nearest_name
    out["has_t0"] = has_t0_col
    out["t0_vehicles"] = t0_veh_col
    out["t0_cam_name"] = t0_cam_col
    out["t0_dist_km"] = t0_dist_col
    out["t0_annotated_uri"] = t0_ann_col
    out["t0_original_uri"] = t0_orig_col
    out["has_camera"] = has_cam_col
    out["Evidencia CCTV"] = ev_label_col

    is_acc = out["Tipo"] == "Accidente"
    is_risk = out["Prediccion"].isin(["ALTA", "MEDIA"])
    out["_p1"] = (is_acc & out["has_t0"]).astype(int)
    out["_p2"] = (is_acc & out["has_camera"]).astype(int)
    out["_p3"] = out["has_t0"].astype(int)
    out["_p4"] = (out["has_camera"] & is_risk).astype(int)
    out["_p5"] = out["has_camera"].astype(int)
    out["_p6"] = is_acc.astype(int)
    out["_p7"] = is_risk.astype(int)
    out = (
        out.sort_values(
            by=["_p1", "t0_vehicles", "_p2", "_p3", "_p4", "_p5", "_p6", "_p7"],
            ascending=False,
        )
        .drop(columns=["_p1", "_p2", "_p3", "_p4", "_p5", "_p6", "_p7"])
        .reset_index(drop=True)
    )
    return out


@st.cache_data(ttl=120, show_spinner=False)
def score_snapshot_cards(incidence_ids: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    """Batch-score a small list of t0 snapshot incidence IDs for ML badges on Home gallery."""
    clean_ids = [str(cid).strip() for cid in incidence_ids if str(cid).strip()]
    if not clean_ids:
        return {}

    raw_records = _recover_recent_captured_incidences(clean_ids)
    by_id = {str(r.get("incidenceId") or "").strip(): r for r in raw_records}
    snaps_map = load_valid_snapshots_map()

    payload_items: list[dict[str, Any]] = []
    ordered_ids: list[str] = []
    for cid in clean_ids:
        rec = by_id.get(cid)
        snap = snaps_map.get(cid)
        if rec is not None:
            lat, lon = clean_coordinates(rec.get("latitude"), rec.get("longitude"))
            sd = rec.get("startDate")
            payload_items.append(
                {
                    "incidence_type": normalize_incidence_type(rec.get("incidenceType")),
                    "cause": str(rec.get("cause") or "Desconocida"),
                    "province": normalize_province(rec.get("province")),
                    "road": normalize_road(rec.get("road")),
                    "city_town": rec.get("cityTown"),
                    "direction": rec.get("direction") or "DESCONOCIDO",
                    "latitude": None if pd.isna(lat) else float(lat),
                    "longitude": None if pd.isna(lon) else float(lon),
                    "pk_start": float(rec["pkStart"]) if rec.get("pkStart") else None,
                    "pk_end": float(rec["pkEnd"]) if rec.get("pkEnd") else None,
                    "start_date": sd,
                    "request_source": "streamlit_home",
                    "include_explanation": False,
                }
            )
            ordered_ids.append(cid)
        elif snap is not None:
            inc_start = snap.get("incidence_start") or snap.get("captured_at")
            payload_items.append(
                {
                    "incidence_type": normalize_incidence_type(snap.get("incidence_type")),
                    "cause": "Desconocida",
                    "province": normalize_province(snap.get("province")),
                    "road": normalize_road(snap.get("road")),
                    "start_date": (
                        inc_start.isoformat() if hasattr(inc_start, "isoformat") else inc_start
                    ),
                    "request_source": "streamlit_home",
                    "include_explanation": False,
                }
            )
            ordered_ids.append(cid)

    if not payload_items:
        return {}

    ok, resp = call_api(
        "/predict/batch",
        method="POST",
        payload={"incidences": payload_items},
        timeout=15,
    )
    if not ok or not isinstance(resp, dict):
        return {}

    out: dict[str, dict[str, Any]] = {}
    for cid, pred in zip(ordered_ids, resp.get("predictions") or [], strict=False):
        out[cid] = {
            "predicted_severity": str(pred.get("predicted_severity") or "-"),
            "confidence_pct": round(float(pred.get("confidence", 0.0)) * 100.0, 1),
        }
    return out


@st.cache_data(ttl=120, show_spinner=False)
def fetch_and_score_live_incidences(max_pages: int = 35) -> tuple[pd.DataFrame, str | None]:
    """Fetch live incidences, score in-domain items in chunks, and attach CCTV evidence."""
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

    snaps_map = load_valid_snapshots_map()
    cutoff_24h = datetime.now(UTC) - timedelta(hours=24)
    missing_captured: list[str] = []
    for inc_id, snap in snaps_map.items():
        if inc_id in seen_ids:
            continue
        cap_ts = pd.to_datetime(snap.get("captured_at"), errors="coerce", utc=True)
        if pd.notna(cap_ts) and cap_ts.to_pydatetime() >= cutoff_24h:
            missing_captured.append(inc_id)
    if missing_captured:
        for rec in _recover_recent_captured_incidences(missing_captured):
            rid = str(rec.get("incidenceId") or "").strip()
            if rid and rid not in seen_ids:
                seen_ids.add(rid)
                raw_items.append(rec)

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

    scored_df = pd.DataFrame(display_rows)
    try:
        cams_df = fetch_active_cameras()
    except Exception:
        cams_df = pd.DataFrame()
    return _attach_camera_and_snapshot_evidence(scored_df, cams_df, snaps_map), None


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


def load_incidence_snapshot(incidence_id: str) -> dict[str, Any] | None:
    """Return validated first-seen (t0) snapshot metadata for an incidence if captured."""
    clean_id = str(incidence_id or "").strip()
    if not clean_id:
        return None
    return load_valid_snapshots_map().get(clean_id)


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
    """Load warehouse counts, latency stats, drift runs, and latest column drift from PostgreSQL."""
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

        latest_cols_df = pd.DataFrame()
        try:
            cols_res = conn.execute(
                text(
                    """
                    SELECT column_name, column_type, stattest_name,
                           ROUND(drift_score::numeric, 4) AS drift_score,
                           drift_detected
                    FROM monitoring.column_drift_metrics
                    WHERE drift_run_id = (
                        SELECT id FROM monitoring.drift_metrics ORDER BY run_at DESC LIMIT 1
                    )
                    ORDER BY drift_detected DESC, drift_score DESC
                    """
                )
            )
            latest_cols_df = pd.DataFrame([dict(r) for r in cols_res.mappings().all()])
        except Exception:
            latest_cols_df = pd.DataFrame()

    return {
        "counts": counts_df,
        "avg_latency_ms": avg_lat,
        "drift": drift_df,
        "latest_columns": latest_cols_df,
    }


def list_evidently_reports() -> list[str]:
    resp = get_s3_client().list_objects_v2(Bucket=settings.minio_bucket_evidently)
    items = [o for o in (resp.get("Contents") or []) if str(o.get("Key", "")).endswith(".html")]
    items.sort(key=lambda o: o.get("LastModified"), reverse=True)
    return [str(o["Key"]) for o in items]


def download_evidently_report(key: str) -> str:
    obj = get_s3_client().get_object(Bucket=settings.minio_bucket_evidently, Key=key)
    return obj["Body"].read().decode("utf-8")
