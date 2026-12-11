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


def test_congestion_endpoints_and_combined_prediction(monkeypatch) -> None:
    from traffic_mlops.training.train_congestion import train_congestion_model

    rng = np.random.default_rng(11)
    n = 160
    hours = rng.integers(0, 24, size=n)
    speeds = np.clip(
        42.0 - 15.0 * np.exp(-((hours - 8) ** 2) / 6.0) + rng.normal(0, 2.0, size=n), 5, 65
    )
    df = pd.DataFrame(
        {
            "meter_id": rng.choice(["5_521", "5_554"], size=n),
            "flow_date": pd.date_range("2026-11-20", periods=n, freq="4h").date,
            "slot_start_min": hours * 60,
            "total_vehicles": rng.integers(50, 800, size=n),
            "speed_avg": speeds,
            "province": "BIZKAIA",
            "description": "Corredor A-8",
            "latitude": 43.263,
            "longitude": -2.935,
            "temp_c": rng.uniform(5, 16, size=n),
            "precip_mm": rng.uniform(0, 4, size=n),
            "precip_3h_mm": rng.uniform(0, 8, size=n),
            "wind_gust_kmh": rng.uniform(5, 45, size=n),
        }
    )
    outcome = train_congestion_model(df, use_mlflow=False, min_r2_floor=-1.0)
    from sklearn.ensemble import RandomForestRegressor

    from traffic_mlops.training.train_congestion import (
        build_congestion_preprocessor,
        extract_congestion_features,
    )

    profiles = outcome["meter_profiles"]
    ff_map = {k: float(v["free_flow_speed_kmh"]) for k, v in profiles.items()}
    pipe = Pipeline(
        [
            ("pre", build_congestion_preprocessor()),
            ("reg", RandomForestRegressor(n_estimators=20, random_state=42)),
        ]
    )
    pipe.fit(extract_congestion_features(df, ff_map), df["speed_avg"])

    serving_state.model = _train_dummy_pipeline()
    serving_state.model_version = "5"
    serving_state.congestion_model = pipe
    serving_state.congestion_version = "1"
    serving_state.congestion_metrics = outcome["best_metrics"]
    serving_state.meter_profiles = profiles
    monkeypatch.setattr(serving_state, "log_predictions", lambda _rows: None)

    client = TestClient(app)
    meters_resp = client.get("/meters/active")
    assert meters_resp.status_code == 200
    assert len(meters_resp.json()) == 2

    cong_resp = client.post(
        "/predict/congestion",
        json={"meter_id": "5_521", "hour": 8, "day_of_week": 2, "temp_c": 10.0},
    )
    assert cong_resp.status_code == 200
    cj = cong_resp.json()
    assert cj["predicted_speed_kmh"] > 0
    assert cj["congestion_level"] in {"FLUIDO", "MODERADO", "CONGESTIONADO"}

    day_resp = client.post("/predict/congestion/day", json={"meter_id": "5_521", "day_of_week": 2})
    assert day_resp.status_code == 200
    assert len(day_resp.json()["hourly"]) == 24

    comb_resp = client.post(
        "/predict",
        json={
            "incidence_type": "Accidente",
            "cause": "Alcance",
            "province": "BIZKAIA",
            "road": "A-8",
            "latitude": 43.263,
            "longitude": -2.935,
            "hour": 8,
            "day_of_week": 2,
            "month": 12,
            "enrich_from_feature_store": False,
        },
    )
    assert comb_resp.status_code == 200
    assert comb_resp.json()["congestion_context"] is not None
    assert comb_resp.json()["congestion_context"]["meter_id"] in {"5_521", "5_554"}

    # Clean up congestion state so other tests stay isolated
    serving_state.congestion_model = None
    serving_state.meter_profiles = {}


def test_unified_camera_and_corridor_endpoints(monkeypatch) -> None:
    import io

    from PIL import Image

    from traffic_mlops.serving.schemas import CameraAnalysisResponse

    mock_cams = pd.DataFrame(
        [
            {
                "camera_id": "2_16",
                "source_id": "2",
                "camera_name": "CCTV 108 - Sabino Arana",
                "road": "A-8",
                "kilometer": 117.3,
                "province": "BIZKAIA",
                "url_image": "http://www.bizkaimove.com/camaras/cam17.jpg",
                "latitude": 43.263,
                "longitude": -2.935,
            }
        ]
    )
    monkeypatch.setattr(serving_app_module, "_load_cameras_catalog", lambda: mock_cams)
    monkeypatch.setattr(
        serving_app_module,
        "_probe_live_camera_urls",
        lambda urls, force_refresh=False: {u: True for u in urls},
    )
    monkeypatch.setattr(serving_state, "load_congestion_model", lambda: False)

    class _DummyEnrichmentLoader:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def lookup_online_enrichment(self, **_kwargs) -> dict:
            return {"temp_c": 12.5, "precip_mm": 0.0}

    monkeypatch.setattr(serving_app_module, "EnrichmentLoader", _DummyEnrichmentLoader)

    buf = io.BytesIO()
    Image.new("RGB", (120, 80), (140, 140, 140)).save(buf, format="JPEG")
    fake_analysis = CameraAnalysisResponse(
        found=True,
        camera_id="2_16",
        camera_name="CCTV 108 - Sabino Arana",
        road="A-8",
        province="BIZKAIA",
        url_image="http://www.bizkaimove.com/camaras/cam17.jpg",
        cv_features={"cam_brightness_mean": 140.0, "cam_fog_visibility_score": 0.5},
        yolo={"yolo_available": True, "vehicle_count": 3, "traffic_level": "Fluido"},
        labels={"luz": "De día", "visibilidad": "Regular", "trafico": "Fluido (3 vehículos)"},
    )
    monkeypatch.setattr(
        serving_app_module,
        "_analyze_camera_candidate",
        lambda cam, include_images=True: fake_analysis,
    )

    client = TestClient(app)

    live_resp = client.get("/cameras/live?only_active=true")
    assert live_resp.status_code == 200
    assert len(live_resp.json()) == 1
    assert live_resp.json()[0]["camera_id"] == "2_16"

    ana_resp = client.get("/cameras/2_16/analyze?include_images=false")
    assert ana_resp.status_code == 200
    assert ana_resp.json()["yolo"]["vehicle_count"] == 3

    corr_resp = client.get("/corridor/status?lat=43.263&lon=-2.935&province=BIZKAIA")
    assert corr_resp.status_code == 200
    assert corr_resp.json()["nearest_camera"]["camera_id"] == "2_16"
