"""FastAPI application for serving Euskadi traffic severity predictions."""

from __future__ import annotations

import base64
import logging
import time
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from traffic_mlops.config import get_settings
from traffic_mlops.features.preprocessing import extract_features
from traffic_mlops.ingestion.api_client import EuskadiTrafficClient
from traffic_mlops.ingestion.enrichment_loader import EnrichmentLoader, normalize_camera_record
from traffic_mlops.serving.model_loader import ServingState, predict_dataframe
from traffic_mlops.serving.schemas import (
    ActiveMeterInfo,
    BatchPredictionRequest,
    BatchPredictionResponse,
    CameraAnalysisResponse,
    CongestionDayResponse,
    CongestionInput,
    CongestionResponse,
    CorridorStatusResponse,
    HealthResponse,
    LiveCameraInfo,
    ModelInfoResponse,
    NearestCameraResponse,
    PredictionResponse,
    TrafficIncidenceInput,
)
from traffic_mlops.vision.camera_cv import (
    describe_camera_features,
    extract_camera_cv_features,
    find_nearest_cameras,
)
from traffic_mlops.vision.yolo_detector import detect_vehicles, render_yolo_detections

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")
logger = logging.getLogger(__name__)

serving_state = ServingState(get_settings())


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Attempt to load both @champion models on startup without blocking boot."""
    serving_state.load_champion_model()
    serving_state.load_congestion_model()
    yield


app = FastAPI(
    title="Euskadi Traffic Severity API",
    description="MLOps serving API predicting road incidence severity in the Basque Country.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _clean_nan(value: Any) -> Any:
    if isinstance(value, float) and np.isnan(value):
        return None
    return value


def _enrich_payload_rows(items: list[TrafficIncidenceInput]) -> list[dict[str, Any]]:
    rows = [item.model_dump() for item in items]
    needs_lookup = any(
        r.get("enrich_from_feature_store", True) and r.get("temp_c") is None for r in rows
    )
    if not needs_lookup:
        return rows

    try:
        enrichment_loader = EnrichmentLoader(serving_state.settings)
        for row in rows:
            if not row.get("enrich_from_feature_store", True):
                continue
            if row.get("temp_c") is not None and row.get("flow_vehicles_15m") is not None:
                continue
            online = enrichment_loader.lookup_online_enrichment(
                province=str(row.get("province") or ""),
                lat=row.get("latitude"),
                lon=row.get("longitude"),
                hour=int(row.get("hour") or 12),
            )
            for k, v in online.items():
                if row.get(k) is None:
                    row[k] = v
    except Exception as exc:
        logger.debug("Online feature store lookup skipped: %s", exc)

    return rows


def _load_cameras_catalog() -> pd.DataFrame:
    try:
        df = EnrichmentLoader(serving_state.settings).load_cameras_dataframe()
        if not df.empty:
            return df
    except Exception as exc:
        logger.debug("PostgreSQL camera catalog unavailable (%s), falling back to API.", exc)

    raw_cams = EuskadiTrafficClient().fetch_cameras(max_pages=25)
    cleaned = [normalize_camera_record(c) for c in raw_cams]
    return pd.DataFrame(cleaned)


def _attach_congestion_context(rows: list[dict[str, Any]]) -> list[dict[str, Any] | None]:
    """Predict nearby road speed/congestion and enrich missing flow_speed_avg."""
    if not serving_state.is_congestion_loaded:
        return [None] * len(rows)

    contexts: list[dict[str, Any] | None] = [None] * len(rows)
    query_indices: list[int] = []
    query_rows: list[dict[str, Any]] = []
    distances: list[float] = []

    for idx, row in enumerate(rows):
        match = serving_state.find_nearest_profiled_meter(
            row.get("latitude"),
            row.get("longitude"),
            max_km=5.0,
        )
        if not match:
            continue
        mid, dist_km = match
        hour_val = int(row.get("hour") if row.get("hour") is not None else 12)
        query_indices.append(idx)
        distances.append(dist_km)
        query_rows.append(
            {
                "meter_id": mid,
                "hour": hour_val,
                "slot_start_min": hour_val * 60,
                "day_of_week": int(
                    row.get("day_of_week") if row.get("day_of_week") is not None else 2
                ),
                "temp_c": row.get("temp_c"),
                "precip_mm": row.get("precip_mm"),
                "precip_3h_mm": row.get("precip_3h_mm"),
                "wind_gust_kmh": row.get("wind_gust_kmh"),
            }
        )

    if query_rows:
        try:
            preds = serving_state.predict_congestion_rows(query_rows)
            for q_idx, dist_km, pred in zip(query_indices, distances, preds, strict=False):
                ctx = {**pred, "distance_km": dist_km}
                contexts[q_idx] = ctx
                if rows[q_idx].get("flow_speed_avg") is None:
                    rows[q_idx]["flow_speed_avg"] = pred["predicted_speed_kmh"]
                if rows[q_idx].get("nearest_meter_dist_km") is None:
                    rows[q_idx]["nearest_meter_dist_km"] = dist_km
        except Exception as exc:
            logger.debug("Congestion context enrichment skipped: %s", exc)

    return contexts


def _run_inference(items: list[TrafficIncidenceInput]) -> tuple[list[PredictionResponse], float]:
    if not serving_state.is_loaded:
        # Try lazy reload once in case model was promoted after API started
        if not serving_state.load_champion_model():
            raise HTTPException(
                status_code=503,
                detail=(
                    "No @champion model is registered in MLflow yet. Run the training DAG first."
                ),
            )

    t0 = time.perf_counter()
    enriched_rows = _enrich_payload_rows(items)
    congestion_contexts = _attach_congestion_context(enriched_rows)
    raw_df = pd.DataFrame(enriched_rows)
    features_df = extract_features(raw_df)

    preds, probas_list, confidences = predict_dataframe(serving_state.model, features_df)
    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    per_item_ms = round(total_ms / max(len(items), 1), 2)

    responses: list[PredictionResponse] = []
    log_rows: list[dict[str, Any]] = []
    model_name = serving_state.settings.mlflow_model_name
    model_version = serving_state.model_version or "unknown"

    for idx, item in enumerate(items):
        feat_row = features_df.iloc[idx]
        responses.append(
            PredictionResponse(
                predicted_severity=preds[idx],
                probabilities=probas_list[idx],
                confidence=confidences[idx],
                model_name=model_name,
                model_version=model_version,
                latency_ms=per_item_ms,
                congestion_context=congestion_contexts[idx],
            )
        )
        log_rows.append(
            {
                "model_name": model_name,
                "model_version": model_version,
                "predicted_class": preds[idx],
                "predicted_proba": confidences[idx],
                "latency_ms": per_item_ms,
                "incidence_type": str(feat_row["incidence_type"]),
                "cause": str(feat_row["cause"]),
                "province": str(feat_row["province"]),
                "road": str(feat_row["road_clean"]),
                "city_town": item.city_town,
                "direction": str(feat_row["direction_clean"]),
                "latitude": _clean_nan(float(feat_row["latitude"])),
                "longitude": _clean_nan(float(feat_row["longitude"])),
                "pk_start": _clean_nan(float(feat_row["pk_start"])),
                "pk_end": _clean_nan(float(feat_row["pk_end"])),
                "hour": int(feat_row["hour"]),
                "day_of_week": int(feat_row["day_of_week"]),
                "month": int(feat_row["month"]),
                "is_weekend": bool(feat_row["is_weekend"]),
                "request_source": item.request_source,
            }
        )

    serving_state.log_predictions(log_rows)
    return responses, total_ms


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_loaded=serving_state.is_loaded,
        model_name=serving_state.settings.mlflow_model_name,
        model_version=serving_state.model_version,
        model_alias=serving_state.settings.mlflow_model_alias,
    )


@app.get("/model-info", response_model=ModelInfoResponse, tags=["System"])
def model_info() -> ModelInfoResponse:
    return ModelInfoResponse(
        model_loaded=serving_state.is_loaded,
        model_name=serving_state.settings.mlflow_model_name,
        model_version=serving_state.model_version,
        model_alias=serving_state.settings.mlflow_model_alias,
        run_id=serving_state.run_id,
        metrics=serving_state.metrics,
        loaded_at=serving_state.loaded_at,
        congestion_model_loaded=serving_state.is_congestion_loaded,
        congestion_model_name=serving_state.settings.mlflow_congestion_model_name,
        congestion_model_version=serving_state.congestion_version,
        congestion_metrics=serving_state.congestion_metrics,
    )


@app.post("/reload-model", response_model=ModelInfoResponse, tags=["System"])
def reload_model() -> ModelInfoResponse:
    ok = serving_state.load_champion_model()
    serving_state.load_congestion_model()
    if not ok:
        raise HTTPException(
            status_code=404,
            detail="Could not load @champion model from MLflow Model Registry.",
        )
    return model_info()


@app.get("/meters/active", response_model=list[ActiveMeterInfo], tags=["Congestion"])
def list_active_meters() -> list[ActiveMeterInfo]:
    """Return profiled traffic sensors with live speed models."""
    if not serving_state.meter_profiles:
        serving_state.load_congestion_model()

    if serving_state.meter_profiles:
        items = [
            ActiveMeterInfo(
                meter_id=mid,
                province=prof.get("province"),
                description=prof.get("description"),
                latitude=prof.get("latitude"),
                longitude=prof.get("longitude"),
                free_flow_speed_kmh=prof.get("free_flow_speed_kmh"),
                mean_speed_kmh=prof.get("mean_speed_kmh"),
                readings=prof.get("readings"),
            )
            for mid, prof in sorted(serving_state.meter_profiles.items())
        ]
        return items

    try:
        df = EnrichmentLoader(serving_state.settings).load_active_speed_meters()
        return [
            ActiveMeterInfo(
                meter_id=str(row["meter_id"]),
                province=row.get("province"),
                description=row.get("description"),
                latitude=float(row["latitude"]),
                longitude=float(row["longitude"]),
                free_flow_speed_kmh=float(row["free_flow_speed_kmh"]),
                mean_speed_kmh=float(row["avg_speed_kmh"]),
                readings=int(row["readings"]),
            )
            for _, row in df.iterrows()
        ]
    except Exception:
        return []


def _ensure_congestion_loaded() -> None:
    if not serving_state.is_congestion_loaded and not serving_state.load_congestion_model():
        raise HTTPException(
            status_code=503,
            detail="Congestion @champion model not loaded yet. Run DAG 05_train_congestion_model.",
        )


@app.post("/predict/congestion", response_model=CongestionResponse, tags=["Congestion"])
def predict_congestion(payload: CongestionInput) -> CongestionResponse:
    _ensure_congestion_loaded()
    slot_min = payload.slot_start_min if payload.slot_start_min is not None else payload.hour * 60
    row = {
        "meter_id": payload.meter_id,
        "hour": payload.hour,
        "slot_start_min": slot_min,
        "day_of_week": payload.day_of_week,
        "temp_c": payload.temp_c,
        "precip_mm": payload.precip_mm,
        "precip_3h_mm": payload.precip_3h_mm,
        "wind_gust_kmh": payload.wind_gust_kmh,
    }
    pred = serving_state.predict_congestion_rows([row])[0]
    return CongestionResponse(
        **pred,
        hour=payload.hour,
        model_name=serving_state.settings.mlflow_congestion_model_name,
    )


@app.post("/predict/congestion/day", response_model=CongestionDayResponse, tags=["Congestion"])
def predict_congestion_day(payload: CongestionInput) -> CongestionDayResponse:
    """Predict full 24-hour speed curve for a given sensor, day of week, and weather scenario."""
    _ensure_congestion_loaded()
    rows = [
        {
            "meter_id": payload.meter_id,
            "hour": h,
            "slot_start_min": h * 60,
            "day_of_week": payload.day_of_week,
            "temp_c": payload.temp_c,
            "precip_mm": payload.precip_mm,
            "precip_3h_mm": payload.precip_3h_mm,
            "wind_gust_kmh": payload.wind_gust_kmh,
        }
        for h in range(24)
    ]
    preds = serving_state.predict_congestion_rows(rows)
    hourly = [
        CongestionResponse(
            **pred,
            hour=h,
            model_name=serving_state.settings.mlflow_congestion_model_name,
        )
        for h, pred in enumerate(preds)
    ]
    return CongestionDayResponse(meter_id=payload.meter_id, hourly=hourly)


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict(incidence: TrafficIncidenceInput) -> PredictionResponse:
    responses, _ = _run_inference([incidence])
    return responses[0]


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Inference"])
def predict_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
    responses, total_ms = _run_inference(payload.incidences)
    return BatchPredictionResponse(
        predictions=responses,
        count=len(responses),
        total_latency_ms=total_ms,
    )


@app.get("/cameras/nearest", response_model=NearestCameraResponse, tags=["Cameras"])
def nearest_camera(
    lat: float = Query(..., description="Latitud WGS84"),
    lon: float = Query(..., description="Longitud WGS84"),
    max_km: float = Query(default=5.0, ge=0.1, le=50.0),
    analyze_image: bool = Query(default=False, description="Extraer métricas CV de la imagen"),
) -> NearestCameraResponse:
    cameras_df = _load_cameras_catalog()
    candidates = find_nearest_cameras(
        lat=lat,
        lon=lon,
        cameras_df=cameras_df,
        max_km=max_km,
        require_image=True,
        max_candidates=15 if analyze_image else 1,
        prioritize_live_sources=analyze_image,
    )
    if not candidates:
        return NearestCameraResponse(found=False)

    cam = candidates[0]
    cv_feats: dict[str, float | int] | None = None
    if analyze_image:
        for candidate in candidates:
            url = candidate.get("url_image")
            if not url:
                continue
            try:
                img_resp = requests.get(str(url), timeout=5)
                img_resp.raise_for_status()
                if "image/" not in str(img_resp.headers.get("Content-Type") or "").lower():
                    continue
                cv_feats = extract_camera_cv_features(img_resp.content)
                cam = candidate
                break
            except Exception as exc:
                logger.warning("Could not analyze camera image %s: %s", url, exc)

    return NearestCameraResponse(
        found=True,
        camera_id=str(cam.get("camera_id") or ""),
        camera_name=cam.get("camera_name"),
        road=cam.get("road"),
        kilometer=cam.get("kilometer"),
        province=cam.get("province"),
        url_image=cam.get("url_image"),
        distance_km=cam.get("distance_km"),
        cv_features=cv_feats,
    )


_LIVE_CAMERA_PROBE_CACHE: dict[str, Any] = {"ts": 0.0, "urls": {}}


def _probe_live_camera_urls(urls: list[str], force_refresh: bool = False) -> dict[str, bool]:
    now = time.time()
    cached_urls: dict[str, bool] = _LIVE_CAMERA_PROBE_CACHE["urls"]
    if (
        not force_refresh
        and cached_urls
        and (now - float(_LIVE_CAMERA_PROBE_CACHE["ts"])) < 300.0
        and all(u in cached_urls for u in urls)
    ):
        return cached_urls

    def _head_check(url: str) -> tuple[str, bool]:
        try:
            r = requests.head(url, timeout=4, allow_redirects=True)
            ct = str(r.headers.get("Content-Type") or "").lower()
            cl = int(r.headers.get("Content-Length") or 0)
            return url, (r.status_code == 200 and "image/" in ct and cl > 1000)
        except Exception:
            return url, False

    results: dict[str, bool] = {}
    with ThreadPoolExecutor(max_workers=15) as pool:
        for url, ok in pool.map(_head_check, urls):
            results[url] = ok

    _LIVE_CAMERA_PROBE_CACHE["ts"] = now
    _LIVE_CAMERA_PROBE_CACHE["urls"] = results
    return results


def _analyze_camera_candidate(
    cam: dict[str, Any],
    include_images: bool = True,
) -> CameraAnalysisResponse | None:
    url = cam.get("url_image")
    if not url:
        return None
    try:
        img_resp = requests.get(str(url), timeout=6)
        img_resp.raise_for_status()
        if "image/" not in str(img_resp.headers.get("Content-Type") or "").lower():
            return None
        img_bytes = img_resp.content
    except Exception as exc:
        logger.warning("Could not fetch camera image %s: %s", url, exc)
        return None

    yolo_res = detect_vehicles(img_bytes)
    cv_feats = extract_camera_cv_features(img_bytes, use_yolo=False)
    veh_count = int(yolo_res.get("vehicle_count", 0))
    if yolo_res.get("yolo_available"):
        cv_feats["cam_vehicle_count"] = veh_count
        cv_feats["cam_heavy_vehicle_count"] = int(yolo_res.get("heavy_vehicles", 0))
        cv_feats["cam_road_clutter_score"] = round(min(1.0, veh_count / 15.0), 4)

    labels = describe_camera_features(cv_feats)
    orig_b64: str | None = None
    ann_b64: str | None = None
    if include_images:
        orig_b64 = base64.b64encode(img_bytes).decode("ascii")
        if yolo_res.get("yolo_available"):
            ann_png = render_yolo_detections(img_bytes, yolo_res.get("detections", []))
            ann_b64 = base64.b64encode(ann_png).decode("ascii")

    return CameraAnalysisResponse(
        found=True,
        camera_id=str(cam.get("camera_id") or ""),
        camera_name=cam.get("camera_name"),
        road=cam.get("road"),
        kilometer=_clean_nan(cam.get("kilometer")),
        province=cam.get("province"),
        url_image=str(url),
        distance_km=cam.get("distance_km"),
        cv_features=cv_feats,
        yolo={k: v for k, v in yolo_res.items() if k != "detections"},
        labels=labels,
        original_image_b64=orig_b64,
        annotated_image_b64=ann_b64,
    )


@app.get("/cameras/live", response_model=list[LiveCameraInfo], tags=["Cameras"])
def list_live_cameras(
    only_active: bool = Query(default=True, description="Filtrar solo feeds con imagen activa"),
    refresh: bool = Query(default=False, description="Forzar recomprobación HTTP"),
) -> list[LiveCameraInfo]:
    """Return Bizkaimove live camera catalog with active HTTP probe status."""
    df = _load_cameras_catalog()
    if df.empty:
        return []

    sub = df[
        (df["source_id"].astype(str) == "2")
        & df["url_image"].fillna("").astype(str).str.startswith("http")
        & df["latitude"].notna()
        & df["longitude"].notna()
    ].copy()
    if sub.empty:
        return []

    urls = sub["url_image"].astype(str).tolist()
    status_map = _probe_live_camera_urls(urls, force_refresh=refresh)

    items: list[LiveCameraInfo] = []
    sub = sub.sort_values(["camera_name", "camera_id"], na_position="last")
    for _, row in sub.iterrows():
        url = str(row["url_image"])
        is_live = bool(status_map.get(url, False))
        if only_active and not is_live:
            continue
        km_val = row.get("kilometer")
        km_clean = float(km_val) if km_val is not None and pd.notna(km_val) else None
        items.append(
            LiveCameraInfo(
                camera_id=str(row["camera_id"]),
                source_id=str(row.get("source_id") or ""),
                camera_name=row.get("camera_name"),
                road=row.get("road"),
                kilometer=km_clean,
                province=row.get("province"),
                url_image=url,
                latitude=float(row["latitude"]),
                longitude=float(row["longitude"]),
                is_live=is_live,
            )
        )
    return items


@app.get("/cameras/{camera_id}/analyze", response_model=CameraAnalysisResponse, tags=["Cameras"])
def analyze_camera_by_id(
    camera_id: str,
    include_images: bool = Query(default=True, description="Devolver imágenes JPEG/PNG en base64"),
) -> CameraAnalysisResponse:
    """Download a live camera frame and run YOLOv8n + brightness/visibility metrics."""
    df = _load_cameras_catalog()
    if df.empty:
        raise HTTPException(status_code=404, detail="Camera catalog unavailable.")

    match = df[df["camera_id"].astype(str) == str(camera_id)]
    if match.empty:
        raise HTTPException(status_code=404, detail=f"Camera '{camera_id}' not found.")

    row = match.iloc[0].to_dict()
    res = _analyze_camera_candidate(row, include_images=include_images)
    if res is None:
        return CameraAnalysisResponse(
            found=False,
            camera_id=str(row.get("camera_id") or ""),
            camera_name=row.get("camera_name"),
            road=row.get("road"),
            province=row.get("province"),
            url_image=row.get("url_image"),
        )
    return res


@app.get("/corridor/status", response_model=CorridorStatusResponse, tags=["Inference"])
def corridor_status(
    lat: float = Query(..., description="Latitud WGS84"),
    lon: float = Query(..., description="Longitud WGS84"),
    province: str = Query(default="BIZKAIA", description="Provincia"),
    hour: int = Query(default=12, ge=0, le=23),
    day_of_week: int = Query(default=2, ge=0, le=6),
    include_camera_image: bool = Query(default=False),
) -> CorridorStatusResponse:
    """Unified point check: Feature Store weather + congestion prediction + nearest YOLO camera."""
    weather: dict[str, Any] = {}
    try:
        online = EnrichmentLoader(serving_state.settings).lookup_online_enrichment(
            province=province,
            lat=lat,
            lon=lon,
            hour=hour,
        )
        for key in ("temp_c", "precip_mm", "precip_3h_mm", "wind_gust_kmh"):
            if key in online:
                weather[key] = online[key]
    except Exception as exc:
        logger.debug("Weather lookup skipped in corridor_status: %s", exc)

    congestion: dict[str, Any] | None = None
    if not serving_state.is_congestion_loaded:
        serving_state.load_congestion_model()
    if serving_state.is_congestion_loaded:
        meter_match = serving_state.find_nearest_profiled_meter(lat, lon, max_km=5.0)
        if meter_match:
            mid, dist_km = meter_match
            pred = serving_state.predict_congestion_rows(
                [
                    {
                        "meter_id": mid,
                        "hour": hour,
                        "slot_start_min": hour * 60,
                        "day_of_week": day_of_week,
                        **weather,
                    }
                ]
            )[0]
            congestion = {**pred, "distance_km": dist_km}

    nearest_cam: CameraAnalysisResponse | None = None
    try:
        cams_df = _load_cameras_catalog()
        candidates = find_nearest_cameras(
            lat=lat,
            lon=lon,
            cameras_df=cams_df,
            max_km=15.0,
            require_image=True,
            max_candidates=6,
            prioritize_live_sources=True,
        )
        for cand in candidates:
            analyzed = _analyze_camera_candidate(cand, include_images=include_camera_image)
            if analyzed and analyzed.found:
                nearest_cam = analyzed
                break
    except Exception as exc:
        logger.debug("Camera lookup skipped in corridor_status: %s", exc)

    return CorridorStatusResponse(
        latitude=lat,
        longitude=lon,
        province=province,
        weather=weather,
        congestion=congestion,
        nearest_camera=nearest_cam,
    )
