"""FastAPI application for serving Euskadi traffic severity predictions."""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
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
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    ModelInfoResponse,
    NearestCameraResponse,
    PredictionResponse,
    TrafficIncidenceInput,
)
from traffic_mlops.vision.camera_cv import extract_camera_cv_features, find_nearest_cameras

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")
logger = logging.getLogger(__name__)

serving_state = ServingState(get_settings())


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Attempt to load the @champion model on startup without blocking boot."""
    serving_state.load_champion_model()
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
    raw_df = pd.DataFrame(_enrich_payload_rows(items))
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
    )


@app.post("/reload-model", response_model=ModelInfoResponse, tags=["System"])
def reload_model() -> ModelInfoResponse:
    ok = serving_state.load_champion_model()
    if not ok:
        raise HTTPException(
            status_code=404,
            detail="Could not load @champion model from MLflow Model Registry.",
        )
    return model_info()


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
