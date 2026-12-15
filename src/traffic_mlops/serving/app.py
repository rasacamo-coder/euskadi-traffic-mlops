"""FastAPI application serving Euskadi traffic severity predictions."""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from traffic_mlops.config import get_settings
from traffic_mlops.features.preprocessing import extract_features
from traffic_mlops.ingestion.loader import TrafficDataLoader
from traffic_mlops.serving.model_loader import (
    ServingState,
    explain_single_prediction,
    extract_global_feature_importances,
    predict_dataframe,
)
from traffic_mlops.serving.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    ExplanationFactor,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
    TrafficIncidenceInput,
)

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
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=serving_state.settings.cors_origin_list,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def _clean_nan(value: Any) -> Any:
    if isinstance(value, (np.floating, float)) and np.isnan(value):
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def _resolve_effective_hour(row: dict[str, Any]) -> int:
    """Resolve effective UTC hour from explicit field or ISO start_date before DB lookup."""
    if row.get("hour") is not None:
        return int(row["hour"])
    raw_start = row.get("start_date")
    if raw_start:
        ts = pd.to_datetime(raw_start, errors="coerce", utc=True)
        if not pd.isna(ts):
            return int(ts.hour)
    return 12


def _enrich_weather_rows(items: list[TrafficIncidenceInput]) -> list[dict[str, Any]]:
    rows = [item.model_dump() for item in items]
    for row in rows:
        row["_weather_source"] = "manual" if row.get("temp_c") is not None else "imputed"

    needs_weather = any(
        r.get("enrich_from_feature_store", True) and r.get("temp_c") is None for r in rows
    )
    needs_osm = any(
        r.get("enrich_from_feature_store", True) and r.get("osm_highway") is None for r in rows
    )

    if needs_weather:
        try:
            loader = TrafficDataLoader(serving_state.settings, engine=serving_state.engine)
            cache: dict[tuple[str, int], dict[str, float]] = {}
            for row in rows:
                if not row.get("enrich_from_feature_store", True) or row.get("temp_c") is not None:
                    continue
                prov = str(row.get("province") or "BIZKAIA")
                hour = _resolve_effective_hour(row)
                key = (prov, hour)
                if key not in cache:
                    cache[key] = loader.lookup_online_weather(prov, hour)
                matched = False
                for k, v in cache[key].items():
                    if row.get(k) is None:
                        row[k] = v
                        matched = True
                if matched:
                    row["_weather_source"] = "feature_store"
        except Exception as exc:
            logger.debug("Online weather lookup skipped: %s", exc)

    if needs_osm:
        try:
            osm_index = serving_state.get_osm_index()
            if osm_index is not None:
                for row in rows:
                    if (
                        not row.get("enrich_from_feature_store", True)
                        or row.get("osm_highway") is not None
                    ):
                        continue
                    match = osm_index.lookup(
                        row.get("latitude"),
                        row.get("longitude"),
                        road_clean=row.get("road"),
                    )
                    for k in (
                        "osm_highway",
                        "osm_lanes",
                        "osm_maxspeed",
                        "osm_is_tunnel",
                        "osm_is_bridge",
                        "osm_is_link",
                    ):
                        val = match.get(k)
                        if val is not None and not (isinstance(val, float) and np.isnan(val)):
                            row[k] = val
        except Exception as exc:
            logger.debug("Online OSM lookup skipped: %s", exc)

    return rows


def _run_inference(items: list[TrafficIncidenceInput]) -> tuple[list[PredictionResponse], float]:
    with serving_state.lock:
        if not serving_state.is_loaded:
            if not serving_state.load_champion_model():
                raise HTTPException(
                    status_code=503,
                    detail=(
                        "No @champion model is registered in MLflow yet. "
                        "Run the training DAG first."
                    ),
                )
        active_model = serving_state.model
        model_version = serving_state.model_version or "unknown"

    t0 = time.perf_counter()
    enriched_rows = _enrich_weather_rows(items)
    raw_df = pd.DataFrame(enriched_rows)
    features_df = extract_features(raw_df)

    preds, probas_list, confidences = predict_dataframe(active_model, features_df)

    explanations: list[list[ExplanationFactor]] = []
    for idx, item in enumerate(items):
        if item.include_explanation:
            base_prob = probas_list[idx].get(preds[idx], confidences[idx])
            raw_factors = explain_single_prediction(
                active_model,
                features_df.iloc[[idx]],
                predicted_class=preds[idx],
                base_proba=base_prob,
            )
            explanations.append([ExplanationFactor(**factor) for factor in raw_factors])
        else:
            explanations.append([])

    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    per_item_ms = round(total_ms / max(len(items), 1), 2)

    responses: list[PredictionResponse] = []
    log_rows: list[dict[str, Any]] = []
    model_name = serving_state.settings.mlflow_model_name

    for idx, item in enumerate(items):
        feat_row = features_df.iloc[idx]
        weather_src = str(enriched_rows[idx].get("_weather_source") or "imputed")
        context_applied = {
            "hour": int(feat_row["hour"]),
            "time_slot": str(feat_row["time_slot"]),
            "temp_c": _clean_nan(float(feat_row["temp_c"])),
            "precip_mm": _clean_nan(float(feat_row["precip_mm"])),
            "wind_gust_kmh": _clean_nan(float(feat_row["wind_gust_kmh"])),
            "weather_source": weather_src,
            "osm_highway": (
                None
                if str(feat_row["osm_highway"]) == "DESCONOCIDO"
                else str(feat_row["osm_highway"])
            ),
            "osm_lanes": _clean_nan(float(feat_row["osm_lanes"])),
            "osm_maxspeed": _clean_nan(float(feat_row["osm_maxspeed"])),
            "osm_is_tunnel": _clean_nan(float(feat_row["osm_is_tunnel"])),
            "osm_is_bridge": _clean_nan(float(feat_row["osm_is_bridge"])),
        }
        responses.append(
            PredictionResponse(
                predicted_severity=preds[idx],
                probabilities=probas_list[idx],
                confidence=confidences[idx],
                model_name=model_name,
                model_version=model_version,
                latency_ms=per_item_ms,
                explanation=explanations[idx],
                context_applied=context_applied,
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
    with serving_state.lock:
        if serving_state.is_loaded and not serving_state.feature_importances:
            serving_state.feature_importances = extract_global_feature_importances(
                serving_state.model
            )
        return ModelInfoResponse(
            model_loaded=serving_state.is_loaded,
            model_name=serving_state.settings.mlflow_model_name,
            model_version=serving_state.model_version,
            model_alias=serving_state.settings.mlflow_model_alias,
            run_id=serving_state.run_id,
            metrics=dict(serving_state.metrics),
            loaded_at=serving_state.loaded_at,
            feature_importances=dict(serving_state.feature_importances),
            feature_set_version=serving_state.feature_set_version,
            n_features=serving_state.n_features,
            permutation_importances=dict(serving_state.permutation_importances),
            evaluation_summary=dict(serving_state.evaluation_summary),
        )


@app.post("/reload-model", response_model=ModelInfoResponse, tags=["System"])
def reload_model(
    x_reload_token: str | None = Header(default=None, alias="X-Reload-Token"),
) -> ModelInfoResponse:
    expected = serving_state.settings.reload_api_token
    if expected and x_reload_token != expected:
        raise HTTPException(status_code=401, detail="Invalid reload token.")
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
