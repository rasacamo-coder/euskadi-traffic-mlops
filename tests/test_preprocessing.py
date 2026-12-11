"""Unit tests for domain normalization and shared feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd

from traffic_mlops.features.preprocessing import (
    ALL_MODEL_FEATURES,
    UNPLANNED_INCIDENCE_TYPES,
    build_preprocessor,
    clean_coordinates,
    extract_features,
    normalize_incidence_type,
    normalize_province,
    normalize_raw_record,
    normalize_severity_level,
)


def test_normalize_province_handles_variants() -> None:
    assert normalize_province("BIZKAIA") == "BIZKAIA"
    assert normalize_province("Vizcaya") == "BIZKAIA"
    assert normalize_province("Gipuzkoa") == "GIPUZKOA"
    assert normalize_province("Alava-Araba") == "ARABA"
    assert normalize_province("Álava") == "ARABA"
    assert normalize_province(None) == "OTRA"


def test_normalize_severity_level_maps_all_levels() -> None:
    assert normalize_severity_level("Blanco") == "BAJA"
    assert normalize_severity_level("Verde") == "BAJA"
    assert normalize_severity_level("T: Abierto C: Abierto A: Abierto") == "BAJA"
    assert normalize_severity_level("Amarillo") == "MEDIA"
    assert normalize_severity_level("Rojo") == "ALTA"
    assert normalize_severity_level("Negro") == "ALTA"
    assert normalize_severity_level("T: Cerrado") == "ALTA"
    assert normalize_severity_level("") is None
    assert normalize_severity_level(None) is None


def test_clean_coordinates_rejects_zero_and_outside_euskadi() -> None:
    lat, lon = clean_coordinates("43.263", "-2.935")
    assert np.isclose(lat, 43.263)
    assert np.isclose(lon, -2.935)

    bad_lat, bad_lon = clean_coordinates("0.0", "0.0")
    assert np.isnan(bad_lat)
    assert np.isnan(bad_lon)


def test_normalize_raw_record_and_extract_features() -> None:
    raw = {
        "incidenceId": "384985",
        "sourceId": "1",
        "incidenceType": "Obras",
        "autonomousRegion": "Euskadi",
        "province": "Gipuzkoa",
        "cause": "Obras",
        "cityTown": "Bergara",
        "startDate": "2026-12-09T08:18:14",
        "incidenceLevel": "Amarillo",
        "road": "AP-1 ",
        "pkStart": "135.0",
        "pkEnd": "137.5",
        "direction": "Eibar",
        "latitude": "43.1069",
        "longitude": "-2.4345",
    }
    cleaned = normalize_raw_record(raw, raw_date="2026-12-09")
    assert cleaned["province"] == "GIPUZKOA"
    assert cleaned["road"] == "AP-1"
    assert cleaned["severity_label"] == "MEDIA"

    features = extract_features(pd.DataFrame([cleaned]))
    assert list(features.columns) == ALL_MODEL_FEATURES
    assert features.loc[0, "segment_length_km"] == 2.5
    assert features.loc[0, "hour"] == 8
    assert features.loc[0, "time_slot"] == "hora_punta_manana"
    assert features.loc[0, "has_valid_coords"] == 1

    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(features)
    assert transformed.shape[0] == 1


def test_normalize_incidence_type_and_cyclical_seasonality() -> None:
    assert normalize_incidence_type("Obra") == "Obras"
    assert normalize_incidence_type("OBRA") == "Obras"
    assert normalize_incidence_type("Otros") == "Otras incidencias"
    assert normalize_incidence_type("EVEN") == "Evento"
    assert "Accidente" in UNPLANNED_INCIDENCE_TYPES
    assert "Obras" not in UNPLANNED_INCIDENCE_TYPES

    feats = extract_features(
        pd.DataFrame(
            [
                {"incidence_type": "Accidente", "province": "BIZKAIA", "start_date": "2026-01-01"},
                {"incidence_type": "Obra", "province": "ARABA", "start_date": "2026-07-02"},
            ]
        )
    )
    assert feats.loc[1, "incidence_type"] == "Obras"
    assert np.isclose(feats.loc[0, "day_of_year_cos"], 1.0, atol=0.02)
    assert feats.loc[1, "day_of_year_cos"] < -0.95
