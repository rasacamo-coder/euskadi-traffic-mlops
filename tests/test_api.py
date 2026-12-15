"""Integration tests for FastAPI serving endpoints."""

from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from traffic_mlops.features.preprocessing import build_preprocessor, extract_features
from traffic_mlops.serving.app import app, serving_state


def _train_dummy_pipeline() -> Pipeline:
    rng = np.random.default_rng(7)
    n = 60
    df = pd.DataFrame(
        {
            "incidence_type": rng.choice(["Accidente", "Obras", "Seguridad vial"], size=n),
            "cause": rng.choice(["Alcance", "Obras", "Avería"], size=n),
            "province": rng.choice(["BIZKAIA", "GIPUZKOA", "ARABA"], size=n),
            "road": rng.choice(["A-8", "AP-8", "N-1"], size=n),
            "direction": rng.choice(["Irun", "Bilbao"], size=n),
            "latitude": rng.uniform(42.8, 43.3, size=n),
            "longitude": rng.uniform(-3.0, -1.9, size=n),
            "pk_start": rng.uniform(1, 100, size=n),
            "pk_end": rng.uniform(1, 105, size=n),
            "hour": rng.integers(0, 24, size=n),
            "day_of_week": rng.integers(0, 7, size=n),
            "month": rng.integers(1, 13, size=n),
        }
    )
    y = rng.choice(["BAJA", "MEDIA", "ALTA"], size=n)
    pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", RandomForestClassifier(n_estimators=20, random_state=42)),
        ]
    )
    pipe.fit(extract_features(df), y)
    return pipe


def test_health_and_predict_endpoints(monkeypatch) -> None:
    serving_state.model = _train_dummy_pipeline()
    serving_state.model_version = "1"
    serving_state.run_id = "test-run-123"
    serving_state.metrics = {"f1_macro": 0.85}
    serving_state.loaded_at = "2026-12-09T10:00:00+00:00"

    logged: list[dict] = []
    monkeypatch.setattr(serving_state, "log_predictions", lambda rows: logged.extend(rows))

    client = TestClient(app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["model_loaded"] is True
    assert health_resp.json()["model_version"] == "1"

    info_resp = client.get("/model-info")
    assert info_resp.status_code == 200
    assert info_resp.json()["metrics"]["f1_macro"] == 0.85

    payload = {
        "incidence_type": "Accidente",
        "cause": "Alcance",
        "province": "BIZKAIA",
        "road": "A-8",
        "city_town": "Bilbao",
        "direction": "Irun",
        "latitude": 43.263,
        "longitude": -2.935,
        "pk_start": 115.0,
        "pk_end": 116.5,
        "hour": 8,
        "day_of_week": 1,
        "month": 12,
        "enrich_from_feature_store": False,
    }
    pred_resp = client.post("/predict", json=payload)
    assert pred_resp.status_code == 200
    body = pred_resp.json()
    assert body["predicted_severity"] in {"BAJA", "MEDIA", "ALTA"}
    assert 0.0 <= body["confidence"] <= 1.0
    assert len(logged) == 1

    # Also test payload with explicit v2 weather features
    v2_payload = {
        **payload,
        "temp_c": 1.5,
        "precip_mm": 6.2,
        "precip_3h_mm": 12.0,
        "wind_gust_kmh": 48.0,
    }
    v2_resp = client.post("/predict", json=v2_payload)
    assert v2_resp.status_code == 200
    assert v2_resp.json()["predicted_severity"] in {"BAJA", "MEDIA", "ALTA"}

    batch_resp = client.post("/predict/batch", json={"incidences": [payload, v2_payload]})
    assert batch_resp.status_code == 200
    assert batch_resp.json()["count"] == 2
    assert len(logged) == 4


def test_predict_enriches_weather_from_feature_store_when_enabled(monkeypatch) -> None:
    serving_state.model = _train_dummy_pipeline()
    serving_state.model_version = "2"
    serving_state.run_id = "test-run-weather"
    serving_state.metrics = {"f1_macro": 0.87}
    serving_state.loaded_at = "2026-12-11T09:00:00+00:00"

    monkeypatch.setattr(serving_state, "log_predictions", lambda _rows: None)

    class _DummyLoader:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def lookup_online_weather(self, province: str, hour: int) -> dict[str, float]:
            assert province == "GIPUZKOA"
            assert hour == 8
            return {
                "temp_c": 4.2,
                "precip_mm": 3.5,
                "precip_3h_mm": 7.0,
                "wind_gust_kmh": 52.0,
            }

    monkeypatch.setattr("traffic_mlops.serving.app.TrafficDataLoader", _DummyLoader)

    client = TestClient(app)
    resp = client.post(
        "/predict",
        json={
            "incidence_type": "Accidente",
            "cause": "Alcance",
            "province": "GIPUZKOA",
            "road": "AP-8",
            "latitude": 43.31,
            "longitude": -1.98,
            "hour": 8,
            "day_of_week": 2,
            "month": 12,
            "enrich_from_feature_store": True,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["predicted_severity"] in {"BAJA", "MEDIA", "ALTA"}
    assert body["model_version"] == "2"


def test_vision_api_config_and_graceful_fallback(monkeypatch) -> None:
    import requests as req_lib

    from traffic_mlops.config import Settings
    from traffic_mlops.frontend.api_client import call_vision_api

    assert Settings().vision_api_url == "http://localhost:8001"

    def _raise_conn(*_args, **_kwargs):
        raise req_lib.ConnectionError("vision-api offline")

    monkeypatch.setattr("traffic_mlops.frontend.api_client.requests.get", _raise_conn)
    ok, payload = call_vision_api("/health", timeout=2)
    assert ok is False
    assert "vision-api offline" in str(payload)


def test_predict_resolves_hour_from_start_date_and_accepts_large_batch(monkeypatch) -> None:
    serving_state.model = _train_dummy_pipeline()
    serving_state.model_version = "15"
    serving_state.run_id = "test-run-hour"
    serving_state.metrics = {"f1_macro": 0.61}
    serving_state.loaded_at = "2026-12-15T07:00:00+00:00"

    queried_hours: list[int] = []
    monkeypatch.setattr(serving_state, "log_predictions", lambda _rows: None)

    class _HourSpyLoader:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def lookup_online_weather(self, province: str, hour: int) -> dict[str, float]:
            queried_hours.append(hour)
            return {
                "temp_c": 6.5,
                "precip_mm": 2.0,
                "precip_3h_mm": 5.0,
                "wind_gust_kmh": 38.0,
            }

    monkeypatch.setattr("traffic_mlops.serving.app.TrafficDataLoader", _HourSpyLoader)

    client = TestClient(app)
    resp = client.post(
        "/predict",
        json={
            "incidence_type": "Accidente",
            "cause": "Alcance",
            "province": "BIZKAIA",
            "road": "A-8",
            "latitude": 43.26,
            "longitude": -2.93,
            "start_date": "2026-12-15T07:15:00",
            "enrich_from_feature_store": True,
        },
    )
    assert resp.status_code == 200
    assert queried_hours == [7]
    body = resp.json()
    assert body["context_applied"]["hour"] == 7
    assert body["context_applied"]["weather_source"] == "feature_store"
    assert body["context_applied"]["temp_c"] == 6.5

    # Verify /predict/batch accepts > 500 items without validation failure
    item_no_enrich = {
        "incidence_type": "Accidente",
        "cause": "Alcance",
        "province": "BIZKAIA",
        "road": "A-8",
        "start_date": "2026-12-15T07:15:00",
        "enrich_from_feature_store": False,
        "include_explanation": False,
    }
    big_batch = client.post("/predict/batch", json={"incidences": [item_no_enrich] * 520})
    assert big_batch.status_code == 200
    assert big_batch.json()["count"] == 520
