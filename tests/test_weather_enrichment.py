"""Unit tests for Open-Meteo weather enrichment and schema alignment."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from traffic_mlops.features.preprocessing import (
    ALL_MODEL_FEATURES,
    WEATHER_FEATURES,
    build_preprocessor,
    extract_features,
)
from traffic_mlops.ingestion.weather_client import PROVINCE_CENTROIDS, OpenMeteoClient
from traffic_mlops.serving.model_loader import align_features_for_model, predict_dataframe


class _MockResponse:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._payload


def test_open_meteo_client_fetches_archive_and_forecast(monkeypatch) -> None:
    today = date.today()
    start = today - timedelta(days=4)
    end = today

    calls: list[str] = []

    def _fake_get(url: str, params: dict, timeout: int) -> _MockResponse:
        calls.append(url)
        assert timeout == 15
        s = date.fromisoformat(params["start_date"])
        return _MockResponse(
            {
                "hourly": {
                    "time": [f"{s.isoformat()}T08:00", f"{s.isoformat()}T09:00"],
                    "temperature_2m": [2.5, 4.0],
                    "precipitation": [1.5, 4.0],
                    "wind_gusts_10m": [45.0, 60.0],
                    "weather_code": [61, 63],
                }
            }
        )

    monkeypatch.setattr("traffic_mlops.ingestion.weather_client.requests.get", _fake_get)

    client = OpenMeteoClient(timeout=15)
    rows = client.fetch_province_weather("BIZKAIA", start, end)

    assert len(calls) == 2
    assert len(rows) == 4
    assert all(r["province"] == "BIZKAIA" for r in rows)
    assert PROVINCE_CENTROIDS["BIZKAIA"] == (43.2630, -2.9350)
    assert any("precip_3h_mm" in r and r["precip_3h_mm"] >= 4.0 for r in rows)


def test_extract_features_weather_risk_flags() -> None:
    df = pd.DataFrame(
        [
            {
                "incidence_type": "Meteorológica",
                "cause": "Nieve",
                "province": "ARABA",
                "road": "N-1",
                "direction": "Vitoria",
                "latitude": 42.85,
                "longitude": -2.67,
                "pk_start": 350.0,
                "pk_end": 355.0,
                "hour": 7,
                "day_of_week": 1,
                "month": 12,
                "temp_c": 1.0,
                "precip_mm": 4.5,
                "precip_3h_mm": 8.0,
                "wind_gust_kmh": 55.0,
            },
            {
                "incidence_type": "Obras",
                "cause": "Obras",
                "province": "BIZKAIA",
                "road": "A-8",
                "direction": "Bilbao",
                "latitude": 43.26,
                "longitude": -2.93,
                "pk_start": 115.0,
                "pk_end": 116.0,
                "hour": 14,
                "day_of_week": 3,
                "month": 6,
                "temp_c": 18.0,
                "precip_mm": 0.0,
                "precip_3h_mm": 0.0,
                "wind_gust_kmh": 15.0,
            },
        ]
    )
    feats = extract_features(df)
    assert list(feats.columns) == ALL_MODEL_FEATURES
    for col in WEATHER_FEATURES:
        assert col in feats.columns

    assert feats.loc[0, "is_freezing_risk"] == 1
    assert feats.loc[0, "is_heavy_rain"] == 1
    assert feats.loc[1, "is_freezing_risk"] == 0
    assert feats.loc[1, "is_heavy_rain"] == 0


def test_align_features_for_model_handles_v1_and_v2_schemas() -> None:
    rng = np.random.default_rng(42)
    n = 40
    raw = pd.DataFrame(
        {
            "incidence_type": rng.choice(["Accidente", "Obras"], size=n),
            "cause": rng.choice(["Alcance", "Obras"], size=n),
            "province": rng.choice(["BIZKAIA", "GIPUZKOA", "ARABA"], size=n),
            "road": rng.choice(["A-8", "N-1"], size=n),
            "direction": rng.choice(["Bilbao", "Irun"], size=n),
            "latitude": rng.uniform(42.8, 43.3, size=n),
            "longitude": rng.uniform(-3.0, -1.9, size=n),
            "pk_start": rng.uniform(1, 50, size=n),
            "pk_end": rng.uniform(1, 55, size=n),
            "hour": rng.integers(0, 24, size=n),
            "day_of_week": rng.integers(0, 7, size=n),
            "month": rng.integers(1, 13, size=n),
        }
    )
    full_feats = extract_features(raw)
    v1_cols = [c for c in ALL_MODEL_FEATURES if c not in WEATHER_FEATURES]
    y = rng.choice(["BAJA", "MEDIA", "ALTA"], size=n)

    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer

    v1_num_cols = [c for c in v1_cols if full_feats[c].dtype.kind in {"i", "u", "f"}]
    v1_pipe = Pipeline(
        [
            (
                "pre",
                ColumnTransformer(
                    [("num", SimpleImputer(strategy="median"), v1_num_cols)],
                    remainder="drop",
                ),
            ),
            ("clf", RandomForestClassifier(n_estimators=10, random_state=42)),
        ]
    )
    v1_pipe.fit(full_feats[v1_cols], y)

    aligned_for_v1 = align_features_for_model(v1_pipe, full_feats)
    assert list(aligned_for_v1.columns) == v1_cols
    preds, probas, confs = predict_dataframe(v1_pipe, full_feats.head(3))
    assert len(preds) == 3
    assert len(probas) == 3
    assert len(confs) == 3

    v2_pipe = Pipeline(
        [
            ("pre", build_preprocessor()),
            ("clf", RandomForestClassifier(n_estimators=10, random_state=42)),
        ]
    )
    v2_pipe.fit(full_feats, y)

    aligned_for_v2 = align_features_for_model(v2_pipe, full_feats[v1_cols])
    assert list(aligned_for_v2.columns) == ALL_MODEL_FEATURES
    assert aligned_for_v2[WEATHER_FEATURES].isna().all().all()
