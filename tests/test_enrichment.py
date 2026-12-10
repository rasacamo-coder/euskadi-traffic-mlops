"""Unit tests for v2 multimodal enrichment: UTM reprojection, flows, weather JWT, and CV."""

from __future__ import annotations

import io
from datetime import date

import jwt
import numpy as np
import pandas as pd
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from PIL import Image, ImageDraw

from traffic_mlops.features.preprocessing import normalize_road
from traffic_mlops.ingestion.enrichment_loader import (
    enrich_incidences_dataframe,
    normalize_camera_record,
    normalize_flow_record,
    parse_kilometer,
    parse_time_rank_minutes,
    reproject_camera_coords,
)
from traffic_mlops.ingestion.weather_client import EuskalmetJWTClient
from traffic_mlops.vision.camera_cv import extract_camera_cv_features


def test_reproject_camera_coords_utm_and_wgs84() -> None:
    # Real Bizkaimove UTM Zone 30N coordinates (Nudo Kukularra, Bizkaia)
    lat_wgs, lon_wgs = reproject_camera_coords("4794665.86", "503178.8")
    assert 43.25 <= lat_wgs <= 43.35
    assert -3.05 <= lon_wgs <= -2.90

    # Real Bilbao WGS84 coordinates should pass through unchanged
    lat2, lon2 = reproject_camera_coords("43.2466489", "-2.9087388")
    assert np.isclose(lat2, 43.246649, atol=1e-4)
    assert np.isclose(lon2, -2.908739, atol=1e-4)

    # Out-of-bounds coordinates are rejected
    bad_lat, bad_lon = reproject_camera_coords("0.0", "0.0")
    assert np.isnan(bad_lat)
    assert np.isnan(bad_lon)


def test_parse_kilometer_and_time_rank() -> None:
    assert parse_kilometer("016+500") == 16.5
    assert parse_kilometer("12.25") == 12.25
    assert parse_kilometer("") is None

    assert parse_time_rank_minutes("07:45 - 08:00") == 465
    assert parse_time_rank_minutes("13:45") == 825
    assert parse_time_rank_minutes("invalid") is None

    assert normalize_road("N - 637") == "N-637"
    cam = normalize_camera_record(
        {
            "cameraId": "77",
            "sourceId": "2",
            "cameraName": "CCTV 300",
            "urlImage": "http://www.bizkaimove.com/camaras/cam1.jpg",
            "latitude": "4794665.86",
            "longitude": "503178.8",
            "road": "N - 637",
            "kilometer": "016+500",
        }
    )
    assert cam["road"] == "N-637"
    assert cam["kilometer"] == 16.5
    assert cam["province"] == "BIZKAIA"
    assert normalize_flow_record({"meterId": "-1", "meterDate": "2026-12-09"}) is None


def test_camera_cv_distinguishes_clear_vs_foggy_image() -> None:
    # 1. Clear high-contrast scene with crisp road markings
    clear_img = Image.new("RGB", (320, 200), (70, 75, 80))
    draw = ImageDraw.Draw(clear_img)
    for y in range(70, 200, 18):
        draw.line([(20, y), (300, y + 10)], fill=(245, 245, 245), width=3)
    draw.rectangle([(120, 110), (170, 145)], fill=(220, 30, 30))
    draw.rectangle([(190, 125), (240, 160)], fill=(20, 190, 240))
    buf_clear = io.BytesIO()
    clear_img.save(buf_clear, format="JPEG")

    # 2. Uniform foggy low-contrast scene
    fog_img = Image.new("RGB", (320, 200), (185, 190, 192))
    buf_fog = io.BytesIO()
    fog_img.save(buf_fog, format="JPEG")

    feats_clear = extract_camera_cv_features(buf_clear.getvalue())
    feats_fog = extract_camera_cv_features(buf_fog.getvalue())

    assert feats_clear["cam_fog_visibility_score"] > feats_fog["cam_fog_visibility_score"]
    assert feats_clear["cam_edge_density"] > feats_fog["cam_edge_density"]
    assert feats_clear["cam_contrast_std"] > feats_fog["cam_contrast_std"]


def test_zero_leakage_enrichment_join() -> None:
    incidences = pd.DataFrame(
        [
            {
                "incidence_id": "inc-1",
                "province": "BIZKAIA",
                "latitude": 43.263,
                "longitude": -2.935,
                "start_date": "2026-12-09T10:30:00+00:00",
                "raw_date": date(2026, 12, 9),
                "severity_label": "MEDIA",
            }
        ]
    )
    weather = pd.DataFrame(
        [
            {
                "province": "BIZKAIA",
                "obs_date": date(2026, 12, 9),
                "hour": 10,
                "temp_c": 9.5,
                "precip_mm": 2.4,
                "precip_3h_mm": 5.1,
                "wind_gust_kmh": 34.0,
                "weather_code": 61,
            }
        ]
    )
    meters = pd.DataFrame([{"meter_id": "5_100", "latitude": 43.264, "longitude": -2.934}])
    flows = pd.DataFrame(
        [
            # 15 minutes BEFORE 10:30 (630 min) -> SHOULD be joined
            {
                "meter_id": "5_100",
                "flow_date": date(2026, 12, 9),
                "slot_start_min": 615,
                "total_vehicles": 240,
                "speed_avg": 62.0,
            },
            # 15 minutes AFTER 10:30 (645 min) -> MUST NOT be joined (zero leakage)
            {
                "meter_id": "5_100",
                "flow_date": date(2026, 12, 9),
                "slot_start_min": 645,
                "total_vehicles": 999,
                "speed_avg": 15.0,
            },
        ]
    )

    enriched = enrich_incidences_dataframe(
        incidences_df=incidences,
        weather_df=weather,
        meters_df=meters,
        flows_df=flows,
    )
    assert enriched.loc[0, "temp_c"] == 9.5
    assert enriched.loc[0, "precip_mm"] == 2.4
    assert enriched.loc[0, "flow_vehicles_15m"] == 240
    assert enriched.loc[0, "flow_speed_avg"] == 62.0
    assert enriched.loc[0, "nearest_meter_dist_km"] < 0.5


def test_euskalmet_jwt_rs256_generation() -> None:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("utf-8")
    public_key = private_key.public_key()

    client = EuskalmetJWTClient(
        private_key_pem=pem,
        email="mlops@euskadi.local",
        issuer="traffic-mlops-test",
    )
    token = client.generate_jwt(ttl_seconds=120)
    decoded = jwt.decode(
        token,
        public_key,
        algorithms=["RS256"],
        audience="met01.apikey",
    )
    assert decoded["iss"] == "traffic-mlops-test"
    assert decoded["version"] == "1.0.0"
    assert decoded["email"] == "mlops@euskadi.local"


def test_align_features_for_model_v1_v2_compat() -> None:
    import numpy as np

    from traffic_mlops.serving.model_loader import align_features_for_model

    class DummyV1Model:
        feature_names_in_ = np.array(["a", "b"])

    class DummyV2Model:
        feature_names_in_ = np.array(["a", "b", "c"])

    df_v2 = pd.DataFrame([{"a": 1.0, "b": 2.0, "c": 3.0}])
    aligned_v1 = align_features_for_model(DummyV1Model(), df_v2)
    assert list(aligned_v1.columns) == ["a", "b"]

    df_v1 = pd.DataFrame([{"a": 1.0, "b": 2.0}])
    aligned_v2 = align_features_for_model(DummyV2Model(), df_v1)
    assert list(aligned_v2.columns) == ["a", "b", "c"]
    assert np.isnan(aligned_v2.loc[0, "c"])


def test_find_nearest_cameras_prioritizes_live_sources() -> None:
    from traffic_mlops.vision.camera_cv import find_nearest_cameras

    cams = pd.DataFrame(
        [
            {
                "camera_id": "5_1",
                "source_id": "5",
                "latitude": 43.263,
                "longitude": -2.935,
                "url_image": "https://www.bilbao.eus/camarastrafico/codec0001/snap_c1.jpg",
            },
            {
                "camera_id": "2_77",
                "source_id": "2",
                "latitude": 43.275,
                "longitude": -2.945,
                "url_image": "http://www.bizkaimove.com/camaras/cam1.jpg",
            },
            {
                "camera_id": "2_far",
                "source_id": "2",
                "latitude": 43.800,
                "longitude": -2.935,
                "url_image": "http://www.bizkaimove.com/camaras/cam99.jpg",
            },
        ]
    )
    results = find_nearest_cameras(
        lat=43.263,
        lon=-2.935,
        cameras_df=cams,
        max_km=10.0,
        require_image=True,
        prioritize_live_sources=True,
    )
    assert [r["camera_id"] for r in results] == ["2_77", "5_1"]


def test_render_camera_analysis_and_plain_language_labels() -> None:
    from traffic_mlops.vision.camera_cv import describe_camera_features, render_camera_analysis

    img = Image.new("RGB", (640, 360), (40, 40, 40))
    draw = ImageDraw.Draw(img)
    for x in range(0, 640, 40):
        draw.rectangle([x, 220, x + 20, 300], fill=(230, 230, 230))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")

    rendered = render_camera_analysis(buf.getvalue())
    for key in ("roi_png", "edges_png"):
        with Image.open(io.BytesIO(rendered[key])) as out:
            assert out.format == "PNG"
            assert out.size == (320, 180)

    night = describe_camera_features(
        {"cam_brightness_mean": 30, "cam_fog_visibility_score": 0.2, "cam_road_clutter_score": 0.1}
    )
    assert night["luz"] == "Noche o muy oscuro"
    assert night["visibilidad"].startswith("Mala")
    day = describe_camera_features(
        {"cam_brightness_mean": 150, "cam_fog_visibility_score": 0.8, "cam_road_clutter_score": 0.9}
    )
    assert day == {
        "luz": "De día",
        "visibilidad": "Buena",
        "actividad": "Alta (muchos contornos en la calzada)",
    }
