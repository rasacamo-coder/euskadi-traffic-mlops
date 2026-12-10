"""Integration tests for FastAPI serving endpoints."""

from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from traffic_mlops.features.preprocessing import build_preprocessor, extract_features
from traffic_mlops.serving import app as serving_app_module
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

    # Also test payload with explicit v2 multimodal features
    v2_payload = {
        **payload,
        "temp_c": 1.5,
        "precip_mm": 6.2,
        "wind_gust_kmh": 48.0,
        "flow_vehicles_15m": 180.0,
        "flow_speed_avg": 54.0,
    }
    v2_resp = client.post("/predict", json=v2_payload)
    assert v2_resp.status_code == 200

    batch_resp = client.post("/predict/batch", json={"incidences": [payload, payload]})
    assert batch_resp.status_code == 200
    assert batch_resp.json()["count"] == 2
    assert len(logged) == 4

    # Test GET /cameras/nearest with mocked catalog
    mock_cams = pd.DataFrame(
        [
            {
                "camera_id": "2_77",
                "camera_name": "CCTV 300 - Kukularra",
                "road": "BI-637",
                "kilometer": 8.5,
                "province": "BIZKAIA",
                "url_image": "http://www.bizkaimove.com/camaras/cam1.jpg",
                "latitude": 43.270,
                "longitude": -2.940,
            }
        ]
    )
    monkeypatch.setattr(serving_app_module, "_load_cameras_catalog", lambda: mock_cams)
    cam_resp = client.get("/cameras/nearest?lat=43.263&lon=-2.935&max_km=5.0")
    assert cam_resp.status_code == 200
    cam_json = cam_resp.json()
    assert cam_json["found"] is True
    assert cam_json["camera_id"] == "2_77"
    assert cam_json["distance_km"] < 2.0
