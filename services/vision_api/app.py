"""Standalone on-demand Vision/YOLO microservice across all live Euskadi CCTV cameras."""

from __future__ import annotations

import base64
import io
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from camera_cv import (
    describe_camera_features,
    extract_camera_cv_features,
    find_nearest_cameras,
)
from fastapi import FastAPI, HTTPException, Query
from PIL import Image
from pyproj import Transformer
from yolo_detector import DEFAULT_YOLO_MODEL_PATH, detect_vehicles, render_yolo_detections

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")
logger = logging.getLogger(__name__)

EUSKADI_TRAFFIC_API_URL = os.getenv(
    "EUSKADI_TRAFFIC_API_URL", "https://api.euskadi.eus/traffic/v1.0"
).rstrip("/")
YOLO_MODEL_PATH = os.getenv("YOLO_MODEL_PATH", DEFAULT_YOLO_MODEL_PATH)
CATALOG_TTL_SECONDS = 6 * 3600

EUSKADI_LAT_MIN = 42.4
EUSKADI_LAT_MAX = 43.55
EUSKADI_LON_MIN = -3.5
EUSKADI_LON_MAX = -1.6

_CATALOG_LOCK = threading.Lock()
_CATALOG_CACHE: dict[str, Any] = {
    "all_df": pd.DataFrame(),
    "active_df": pd.DataFrame(),
    "expires_at": 0.0,
}

app = FastAPI(
    title="Euskadi Traffic Vision API",
    description="On-demand CCTV catalog and ROI-assisted YOLOv8n vehicle detection microservice.",
    version="0.2.0",
)


@lru_cache(maxsize=1)
def _utm30n_to_wgs84() -> Transformer:
    return Transformer.from_crs("EPSG:25830", "EPSG:4326", always_xy=True)


def _safe_float(val: Any) -> float | None:
    try:
        if val is None or val == "":
            return None
        return float(val)
    except (TypeError, ValueError):
        return None


def _reproject_coords(lat_raw: Any, lon_raw: Any) -> tuple[float | None, float | None]:
    lat_f = _safe_float(lat_raw)
    lon_f = _safe_float(lon_raw)
    if lat_f is None or lon_f is None:
        return None, None

    if abs(lat_f) > 90.0 or abs(lon_f) > 90.0:
        lon_wgs, lat_wgs = _utm30n_to_wgs84().transform(lon_f, lat_f)
        lat_f, lon_f = float(lat_wgs), float(lon_wgs)

    if EUSKADI_LAT_MIN <= lat_f <= EUSKADI_LAT_MAX and EUSKADI_LON_MIN <= lon_f <= EUSKADI_LON_MAX:
        return round(lat_f, 6), round(lon_f, 6)
    return None, None


def _infer_province(lat: float, lon: float) -> str:
    if lat < 42.98:
        return "ARABA"
    if lon < -2.45:
        return "BIZKAIA"
    return "GIPUZKOA"


def _normalize_province(raw: Any, lat: float, lon: float) -> str:
    txt = str(raw or "").strip().upper()
    if "BIZK" in txt or "VIZC" in txt:
        return "BIZKAIA"
    if "GIP" in txt or "GUIP" in txt:
        return "GIPUZKOA"
    if "ARAB" in txt or "ALAV" in txt or "ÁLAV" in txt:
        return "ARABA"
    return _infer_province(lat, lon)


def _resolve_camera_image_url(raw: dict[str, Any]) -> str | None:
    """Resolve current working image URLs across Open Data Euskadi camera providers."""
    source_id = str(raw.get("sourceId") or "").strip()
    raw_url = str(raw.get("urlImage") or "").strip()
    cam_id = str(raw.get("cameraId") or "").strip()

    # Municipal bilbao.eus URLs currently return 404 for static JPG snapshots
    if source_id == "5":
        return None

    # Trafikoa Basque Government cameras moved from www.trafikoa.* to apps.trafikoa.euskadi.eus
    if source_id in {"1", "7"}:
        if "/camaras/" in raw_url:
            fname = raw_url.split("/camaras/")[-1].strip()
            if fname:
                return f"https://apps.trafikoa.euskadi.eus/static/files/tr/camaras/{fname}"
        if cam_id:
            return f"https://apps.trafikoa.euskadi.eus/static/files/tr/camaras/{cam_id}.jpg"
        return None

    # Bizkaimove: preserve direct URL or synthesize from cameraId when missing
    if source_id == "2":
        if raw_url.startswith("http"):
            return raw_url
        if cam_id:
            return f"https://www.bizkaimove.eus/camaras/cam{cam_id}.jpg"
        return None

    if raw_url.startswith("http"):
        return raw_url
    return None


def _probe_camera_url(url: str, timeout: int = 5) -> bool:
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        resp = requests.head(url, timeout=timeout, headers=headers, allow_redirects=True)
        if resp.status_code == 405:
            resp = requests.get(
                url, timeout=timeout, headers=headers, stream=True, allow_redirects=True
            )
            resp.close()
        if not resp.ok:
            return False
        clen = resp.headers.get("Content-Length")
        if clen is not None:
            try:
                if int(clen) < 10000:
                    return False
            except ValueError:
                pass
        ctype = str(resp.headers.get("Content-Type") or "").lower()
        if "text/html" in ctype:
            return False
        return "image" in ctype or ctype == ""
    except Exception:
        return False


def _fetch_cameras_catalog_from_api(max_pages: int = 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    headers = {"Accept": "application/json", "User-Agent": "EuskadiTrafficVision/1.0"}

    for page in range(1, max_pages + 1):
        resp = requests.get(
            f"{EUSKADI_TRAFFIC_API_URL}/cameras",
            params={"_page": page},
            headers=headers,
            timeout=15,
        )
        resp.raise_for_status()
        payload = resp.json()
        items = payload.get("cameras") or []
        if not items:
            break

        for raw in items:
            url_image = _resolve_camera_image_url(raw)
            if not url_image:
                continue
            lat, lon = _reproject_coords(raw.get("latitude"), raw.get("longitude"))
            if lat is None or lon is None:
                continue

            source_id = str(raw.get("sourceId") or "0").strip()
            cam_id = f"{source_id}_{raw.get('cameraId', '')}".strip("_")
            if not cam_id:
                continue

            rows.append(
                {
                    "camera_id": cam_id,
                    "source_id": source_id,
                    "camera_name": str(raw.get("cameraName") or f"Camara {cam_id}").strip(),
                    "road": str(raw.get("road") or "DESCONOCIDA").strip().upper(),
                    "province": _normalize_province(raw.get("province"), lat, lon),
                    "url_image": url_image,
                    "latitude": lat,
                    "longitude": lon,
                }
            )

        total_pages = int(payload.get("totalPages") or 1)
        if page >= total_pages:
            break

    if not rows:
        return pd.DataFrame(), pd.DataFrame()

    all_df = pd.DataFrame(rows).drop_duplicates(subset=["camera_id"]).reset_index(drop=True)
    with ThreadPoolExecutor(max_workers=16) as pool:
        live_mask = list(pool.map(_probe_camera_url, all_df["url_image"].tolist()))

    active_df = all_df[live_mask].reset_index(drop=True)
    logger.info(
        "Camera catalog refreshed: %s candidates, %s verified active across %s",
        len(all_df),
        len(active_df),
        active_df["province"].value_counts().to_dict() if not active_df.empty else {},
    )
    return all_df, active_df


def get_active_cameras(force_refresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    now = time.monotonic()
    with _CATALOG_LOCK:
        cached_active = _CATALOG_CACHE["active_df"]
        cached_all = _CATALOG_CACHE["all_df"]
        if (
            not force_refresh
            and not cached_active.empty
            and now < float(_CATALOG_CACHE["expires_at"])
        ):
            return cached_all, cached_active

    try:
        fresh_all, fresh_active = _fetch_cameras_catalog_from_api()
    except Exception as exc:
        logger.warning("Failed to refresh cameras catalog from Euskadi API: %s", exc)
        return _CATALOG_CACHE["all_df"], _CATALOG_CACHE["active_df"]

    with _CATALOG_LOCK:
        if not fresh_all.empty:
            _CATALOG_CACHE["all_df"] = fresh_all
            _CATALOG_CACHE["active_df"] = fresh_active if not fresh_active.empty else fresh_all
            _CATALOG_CACHE["expires_at"] = time.monotonic() + CATALOG_TTL_SECONDS
        return _CATALOG_CACHE["all_df"], _CATALOG_CACHE["active_df"]


def _fetch_camera_image(url: str, timeout: int = 8) -> bytes | None:
    try:
        resp = requests.get(
            url,
            timeout=timeout,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        if not resp.ok or len(resp.content) < 10000:
            return None
        with Image.open(io.BytesIO(resp.content)) as img:
            img.verify()
        return resp.content
    except Exception:
        return None


def _visual_traffic_label(yolo_res: dict[str, Any]) -> str:
    if not yolo_res.get("yolo_available"):
        return "Analisis YOLO no disponible"
    veh = int(yolo_res.get("vehicle_count") or 0)
    if veh == 0:
        return "Sin vehiculos visibles"
    if veh <= 5:
        return f"Fluido ({veh} vehiculos)"
    if veh <= 14:
        return f"Moderado ({veh} vehiculos)"
    return f"Denso / posible retencion ({veh} vehiculos)"


def _analyze_camera_record(
    cam: dict[str, Any],
    image_bytes: bytes,
    distance_km: float,
    candidates_checked: int,
    include_images: bool,
    t0: float,
) -> dict[str, Any]:
    yolo_res = detect_vehicles(image_bytes, use_road_roi=True)
    cv_feats = extract_camera_cv_features(image_bytes, use_yolo=False)
    labels = describe_camera_features(cv_feats)
    labels["trafico"] = _visual_traffic_label(yolo_res)

    original_b64: str | None = None
    annotated_b64: str | None = None
    if include_images:
        original_b64 = base64.b64encode(image_bytes).decode("ascii")
        detections = yolo_res.get("detections") or []
        annotated_bytes = render_yolo_detections(image_bytes, detections)
        annotated_b64 = base64.b64encode(annotated_bytes).decode("ascii")

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "found": True,
        "camera_id": cam["camera_id"],
        "camera_name": cam["camera_name"],
        "road": cam["road"],
        "province": cam["province"],
        "latitude": float(cam["latitude"]),
        "longitude": float(cam["longitude"]),
        "distance_km": round(float(distance_km), 2),
        "url_image": cam["url_image"],
        "candidates_checked": candidates_checked,
        "yolo": yolo_res,
        "cv_features": cv_feats,
        "labels": labels,
        "original_image_b64": original_b64,
        "annotated_image_b64": annotated_b64,
        "latency_ms": latency_ms,
    }


@app.get("/health")
def health() -> dict[str, Any]:
    all_df, active_df = get_active_cameras()
    return {
        "status": "ok",
        "service": "vision-api",
        "yolo_model_exists": Path(YOLO_MODEL_PATH).exists(),
        "cameras_cached": int(len(all_df)),
        "active_cameras": int(len(active_df)),
    }


@app.get("/cameras/active")
def list_active_cameras() -> dict[str, Any]:
    _, active_df = get_active_cameras()
    if active_df.empty:
        return {"count": 0, "by_province": {}, "cameras": []}
    by_prov = {str(k): int(v) for k, v in active_df["province"].value_counts().to_dict().items()}
    return {
        "count": int(len(active_df)),
        "by_province": by_prov,
        "cameras": active_df.to_dict(orient="records"),
    }


@app.get("/cameras/{camera_id}/analyze")
def analyze_camera_by_id(
    camera_id: str,
    include_images: bool = Query(True, description="Include base64 camera images"),
) -> dict[str, Any]:
    t0 = time.perf_counter()
    _, active_df = get_active_cameras()
    match = active_df[active_df["camera_id"] == camera_id]
    if match.empty:
        raise HTTPException(status_code=404, detail=f"Camara {camera_id} no encontrada.")

    cam = match.iloc[0].to_dict()
    image_bytes = _fetch_camera_image(str(cam["url_image"]))
    if image_bytes is None:
        return {
            "found": False,
            "camera_id": camera_id,
            "reason": f"La camara {camera_id} no devolvio una imagen valida en este instante.",
        }

    return _analyze_camera_record(
        cam=cam,
        image_bytes=image_bytes,
        distance_km=0.0,
        candidates_checked=1,
        include_images=include_images,
        t0=t0,
    )


@app.get("/nearest-analyze")
def nearest_analyze(
    lat: float = Query(..., description="Incidence latitude (WGS84)"),
    lon: float = Query(..., description="Incidence longitude (WGS84)"),
    max_km: float = Query(3.0, ge=0.2, le=25.0, description="Maximum radius in km"),
    include_images: bool = Query(True, description="Include base64 camera images"),
) -> dict[str, Any]:
    t0 = time.perf_counter()
    _, active_df = get_active_cameras()
    if active_df.empty:
        return {
            "found": False,
            "distance_km": None,
            "candidates_checked": 0,
            "reason": "Catalogo de camaras temporalmente no disponible.",
        }

    candidates = find_nearest_cameras(
        lat=lat,
        lon=lon,
        cameras_df=active_df,
        max_km=max_km,
        require_image=True,
        max_candidates=6,
        prioritize_live_sources=False,
    )
    if not candidates:
        return {
            "found": False,
            "distance_km": None,
            "candidates_checked": 0,
            "reason": f"Sin camara publica con imagen activa en un radio de {max_km:.1f} km.",
        }

    selected_cam: dict[str, Any] | None = None
    image_bytes: bytes | None = None
    checked = 0

    for cam in candidates:
        checked += 1
        raw_bytes = _fetch_camera_image(str(cam["url_image"]))
        if raw_bytes is not None:
            selected_cam = cam
            image_bytes = raw_bytes
            break

    if selected_cam is None or image_bytes is None:
        return {
            "found": False,
            "distance_km": None,
            "candidates_checked": checked,
            "reason": f"Sin camara publica con imagen activa en un radio de {max_km:.1f} km.",
        }

    return _analyze_camera_record(
        cam=selected_cam,
        image_bytes=image_bytes,
        distance_km=float(selected_cam["distance_km"]),
        candidates_checked=checked,
        include_images=include_images,
        t0=t0,
    )
