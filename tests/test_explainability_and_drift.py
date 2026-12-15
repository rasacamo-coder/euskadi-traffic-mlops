"""Unit tests for XAI explanations, reload auth, engine reuse, and drift monitoring."""

from __future__ import annotations

from datetime import date, timedelta
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from traffic_mlops.config import Settings
from traffic_mlops.features.preprocessing import build_preprocessor, extract_features
from traffic_mlops.ingestion.loader import TrafficDataLoader
from traffic_mlops.monitoring import drift as drift_mod
from traffic_mlops.serving.app import app, serving_state
from traffic_mlops.serving.model_loader import (
    explain_single_prediction,
    extract_global_feature_importances,
)


def _sample_pipeline() -> tuple[Pipeline, pd.DataFrame]:
    rng = np.random.default_rng(19)
    n = 90
    raw = pd.DataFrame(
        {
            "incidence_type": rng.choice(["Accidente", "Obras", "Meteorológica"], size=n),
            "cause": rng.choice(["Alcance", "Obras", "Nieve"], size=n),
            "province": rng.choice(["BIZKAIA", "GIPUZKOA", "ARABA"], size=n),
            "road": rng.choice(["A-8", "AP-8", "N-1"], size=n),
            "direction": rng.choice(["Irun", "Bilbao"], size=n),
            "latitude": rng.uniform(42.8, 43.3, size=n),
            "longitude": rng.uniform(-3.0, -1.9, size=n),
            "pk_start": rng.uniform(5, 110, size=n),
            "pk_end": rng.uniform(6, 115, size=n),
            "hour": rng.integers(0, 24, size=n),
            "day_of_week": rng.integers(0, 7, size=n),
            "month": rng.integers(1, 13, size=n),
            "temp_c": rng.uniform(-2.0, 24.0, size=n),
            "precip_mm": rng.uniform(0.0, 12.0, size=n),
            "precip_3h_mm": rng.uniform(0.0, 22.0, size=n),
            "wind_gust_kmh": rng.uniform(5.0, 70.0, size=n),
        }
    )
    y = rng.choice(["BAJA", "MEDIA", "ALTA"], size=n)
    feats = extract_features(raw)
    pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", RandomForestClassifier(n_estimators=25, random_state=42)),
        ]
    )
    pipe.fit(feats, y)
    return pipe, feats


def test_global_importances_and_local_xai_endpoint(monkeypatch) -> None:
    pipe, feats = _sample_pipeline()
    importances = extract_global_feature_importances(pipe)
    assert importances
    assert abs(sum(importances.values()) - 1.0) <= 0.02

    probs = pipe.predict_proba(feats.iloc[[0]])[0]
    classes = [str(c) for c in pipe.classes_]
    best_idx = int(np.argmax(probs))
    factors = explain_single_prediction(
        pipe,
        feats.iloc[[0]],
        predicted_class=classes[best_idx],
        base_proba=float(probs[best_idx]),
        top_k=4,
    )
    assert len(factors) <= 4
    for item in factors:
        assert item["direction"] in {"up", "down"}
        assert isinstance(item["impact"], float)

    monkeypatch.setattr(serving_state, "model", pipe)
    monkeypatch.setattr(serving_state, "model_version", "99")
    monkeypatch.setattr(serving_state, "feature_importances", importances)
    monkeypatch.setattr(serving_state, "metrics", {"f1_macro": 0.61})
    monkeypatch.setattr(serving_state, "log_predictions", lambda _rows: None)

    client = TestClient(app)
    info = client.get("/model-info")
    assert info.status_code == 200
    assert info.json()["feature_importances"] == importances

    pred = client.post(
        "/predict",
        json={
            "incidence_type": "Accidente",
            "cause": "Alcance",
            "province": "BIZKAIA",
            "road": "A-8",
            "direction": "Irun",
            "hour": 8,
            "day_of_week": 1,
            "month": 12,
            "enrich_from_feature_store": False,
            "include_explanation": True,
        },
    )
    assert pred.status_code == 200
    body = pred.json()
    assert isinstance(body["explanation"], list)


def test_reload_model_token_protection(monkeypatch) -> None:
    monkeypatch.setattr(serving_state.settings, "reload_api_token", "secret-token")
    monkeypatch.setattr(serving_state, "load_champion_model", lambda: True)

    client = TestClient(app)
    unauth = client.post("/reload-model")
    assert unauth.status_code == 401

    wrong = client.post("/reload-model", headers={"X-Reload-Token": "wrong"})
    assert wrong.status_code == 401

    ok = client.post("/reload-model", headers={"X-Reload-Token": "secret-token"})
    assert ok.status_code == 200


def test_traffic_data_loader_reuses_injected_engine() -> None:
    sentinel_engine = MagicMock()
    loader = TrafficDataLoader(Settings(), engine=sentinel_engine)
    assert loader.engine is sentinel_engine


def test_drift_monitoring_date_split_and_prediction_drift(monkeypatch) -> None:
    rng = np.random.default_rng(31)
    n_ref, n_cur = 60, 25
    today = date(2026, 12, 15)
    ref_dates = [today - timedelta(days=int(d)) for d in rng.integers(10, 40, size=n_ref)]
    cur_dates = [today - timedelta(days=int(d)) for d in rng.integers(0, 6, size=n_cur)]

    df = pd.DataFrame(
        {
            "incidence_id": [f"id-{i}" for i in range(n_ref + n_cur)],
            "incidence_type": rng.choice(["Accidente", "Obras", "Retención"], size=n_ref + n_cur),
            "province": rng.choice(["BIZKAIA", "GIPUZKOA", "ARABA"], size=n_ref + n_cur),
            "cause": rng.choice(["Alcance", "Obras"], size=n_ref + n_cur),
            "city_town": ["Bilbao"] * (n_ref + n_cur),
            "start_date": ["2026-12-10T08:00:00+00:00"] * (n_ref + n_cur),
            "pk_start": rng.uniform(10, 90, size=n_ref + n_cur),
            "pk_end": rng.uniform(11, 95, size=n_ref + n_cur),
            "direction": ["Irun"] * (n_ref + n_cur),
            "road": rng.choice(["A-8", "AP-8"], size=n_ref + n_cur),
            "latitude": rng.uniform(42.9, 43.3, size=n_ref + n_cur),
            "longitude": rng.uniform(-3.0, -2.0, size=n_ref + n_cur),
            "incidence_level": ["Amarillo"] * (n_ref + n_cur),
            "severity_label": rng.choice(["BAJA", "MEDIA", "ALTA"], size=n_ref + n_cur),
            "raw_date": ref_dates + cur_dates,
            "temp_c": rng.uniform(4.0, 18.0, size=n_ref + n_cur),
            "precip_mm": rng.uniform(0.0, 4.0, size=n_ref + n_cur),
            "precip_3h_mm": rng.uniform(0.0, 8.0, size=n_ref + n_cur),
            "wind_gust_kmh": rng.uniform(10.0, 45.0, size=n_ref + n_cur),
        }
    )

    monkeypatch.setattr(
        drift_mod.TrafficDataLoader,
        "load_enriched_labeled_dataframe",
        lambda self, lookback_days=None: df.copy(),
    )
    monkeypatch.setattr(
        drift_mod, "_upload_html_report", lambda report, settings, run_ts: "s3://mock/r.html"
    )
    persisted: dict = {}

    def _fake_persist(summary, reference_window, current_window, report_s3_uri, settings):
        persisted["summary"] = summary
        return 42

    monkeypatch.setattr(drift_mod, "_persist_metrics_to_postgres", _fake_persist)

    fake_conn = MagicMock()
    fake_conn.__enter__.return_value = fake_conn
    fake_conn.execute.return_value.scalars.return_value.all.return_value = ["MEDIA"] * 20 + [
        "ALTA"
    ] * 10
    fake_engine = MagicMock()
    fake_engine.connect.return_value = fake_conn
    monkeypatch.setattr(drift_mod.TrafficDataLoader, "engine", property(lambda self: fake_engine))
    monkeypatch.setattr(
        drift_mod.TrafficDataLoader,
        "__init__",
        lambda self, settings=None, engine=None: (
            setattr(self, "_engine", None) or setattr(self, "settings", settings)
        ),
    )

    result = drift_mod.run_drift_monitoring(reference_days=45, current_days=7, settings=Settings())
    assert result["n_reference"] == n_ref
    assert result["n_current"] == n_cur
    assert result["prediction_drift"] is not None
    assert 0.0 <= result["prediction_drift"] <= 1.0
    assert persisted["summary"]["prediction_drift"] == result["prediction_drift"]


def test_permutation_importances_and_frontend_chunking_filters_ood(monkeypatch) -> None:
    from traffic_mlops.frontend import api_client as fe_client
    from traffic_mlops.serving.model_loader import (
        _CATEGORICAL_NEUTRAL_VALUES,
        compute_semantic_permutation_importances,
    )

    assert _CATEGORICAL_NEUTRAL_VALUES["time_slot"] == "mediodia"
    assert _CATEGORICAL_NEUTRAL_VALUES["road_clean"] == "DESCONOCIDA"

    pipe, feats = _sample_pipeline()
    y = pd.Series(pipe.predict(feats))
    perm_imp = compute_semantic_permutation_importances(pipe, feats, y, n_repeats=2)
    assert perm_imp
    assert abs(sum(perm_imp.values()) - 1.0) <= 0.03

    # Build 260 in-domain + 150 OOD routine rows -> should chunk into [200, 60] without hitting 500
    raw_items = [
        {
            "incidenceId": f"acc-{i}",
            "incidenceType": "Accidente",
            "province": "BIZKAIA",
            "road": "A-8",
            "latitude": 43.26,
            "longitude": -2.93,
            "startDate": "2026-12-15T18:05:03",
        }
        for i in range(260)
    ] + [
        {
            "incidenceId": f"puerto-{i}",
            "incidenceType": "Puertos de montaña",
            "province": "ARABA",
            "road": "A-2622",
            "latitude": 42.90,
            "longitude": -2.85,
            "startDate": "2026-12-15T06:00:00",
        }
        for i in range(150)
    ]

    class _FakeTrafficClient:
        def fetch_incidences_by_date(self, _d, max_pages=35):
            return raw_items

    batch_sizes: list[int] = []

    def _fake_call_api(path: str, method: str = "GET", payload=None, **_kwargs):
        assert path == "/predict/batch"
        assert method == "POST"
        batch_sizes.append(len(payload["incidences"]))
        return True, {
            "predictions": [
                {
                    "predicted_severity": "MEDIA",
                    "confidence": 0.72,
                    "probabilities": {"BAJA": 0.14, "MEDIA": 0.72, "ALTA": 0.14},
                }
                for _ in payload["incidences"]
            ]
        }

    fe_client.fetch_and_score_live_incidences.clear()
    monkeypatch.setattr(fe_client, "EuskadiTrafficClient", _FakeTrafficClient)
    monkeypatch.setattr(fe_client, "call_api", _fake_call_api)
    monkeypatch.setattr(fe_client, "load_valid_snapshots_map", lambda: {})
    monkeypatch.setattr(fe_client, "fetch_active_cameras", lambda: pd.DataFrame())

    df, err = fe_client.fetch_and_score_live_incidences(max_pages=35)
    assert err is None
    assert len(df) == 410
    assert batch_sizes == [200, 60]
    assert int((df["Prediccion"] == "RUTINARIO").sum()) == 150
    assert int((df["Estado"] == "Fuera del modelo").sum()) == 150
    fe_client.fetch_and_score_live_incidences.clear()


def test_attach_camera_evidence_prioritizes_captured_accidents() -> None:
    from traffic_mlops.frontend.api_client import _attach_camera_and_snapshot_evidence
    from traffic_mlops.frontend.styles import context_applied_html

    base_df = pd.DataFrame(
        [
            {
                "incidence_id": "other-nocam",
                "Tipo": "Seguridad vial",
                "Prediccion": "MEDIA",
                "lat": 43.1,
                "lon": -2.5,
            },
            {
                "incidence_id": "acc-t0",
                "Tipo": "Accidente",
                "Prediccion": "ALTA",
                "lat": 43.33,
                "lon": -2.99,
            },
            {
                "incidence_id": "acc-livecam",
                "Tipo": "Accidente",
                "Prediccion": "MEDIA",
                "lat": 43.26,
                "lon": -2.93,
            },
        ]
    )
    cams_df = pd.DataFrame(
        [
            {
                "camera_id": "c1",
                "camera_name": "Bilbao Centro",
                "latitude": 43.261,
                "longitude": -2.931,
            }
        ]
    )
    snaps_map = {
        "acc-t0": {
            "incidence_id": "acc-t0",
            "camera_name": "Bomberos Artaza",
            "distance_km": 0.01,
            "vehicle_count": 8,
            "annotated_s3_uri": "s3://cctv-snapshots/a.jpg",
            "original_s3_uri": "s3://cctv-snapshots/o.jpg",
        }
    }
    enriched = _attach_camera_and_snapshot_evidence(base_df, cams_df, snaps_map)
    assert list(enriched["incidence_id"]) == ["acc-t0", "acc-livecam", "other-nocam"]
    assert enriched.iloc[0]["Evidencia CCTV"] == "Foto t0 (8 veh)"
    assert enriched.iloc[1]["has_camera"]

    ctx_html = context_applied_html(
        {
            "hour": 18,
            "time_slot": "hora_punta_tarde",
            "temp_c": 11.5,
            "weather_source": "feature_store",
            "osm_highway": "motorway",
            "osm_lanes": 3,
            "osm_maxspeed": 120,
        }
    )
    assert "Hora punta tarde" in ctx_html
    assert "Autopista" in ctx_html
