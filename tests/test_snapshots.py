"""Unit tests for first-seen (t0) CCTV snapshot capture service."""

from __future__ import annotations

import base64
from unittest.mock import MagicMock

from botocore.exceptions import ClientError
from sqlalchemy import create_engine, event, text
from sqlalchemy.pool import StaticPool

from traffic_mlops.config import Settings
from traffic_mlops.ingestion import snapshots as snap_mod
from traffic_mlops.ingestion.snapshots import SnapshotCaptureService


def _sqlite_dw_engine():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _attach_dw(dbapi_conn, _record) -> None:
        dbapi_conn.execute("ATTACH DATABASE ':memory:' AS dw")

    return engine


def _mock_s3():
    s3 = MagicMock()
    s3.head_bucket.side_effect = ClientError(
        {"Error": {"Code": "404", "Message": "Not Found"}},
        "HeadBucket",
    )
    return s3


def test_capture_new_incidences_filters_captures_and_dedupes(monkeypatch) -> None:
    engine = _sqlite_dw_engine()
    s3 = _mock_s3()

    sample_incidences = [
        {
            "incidenceId": "INC-ACC-1",
            "incidenceType": "Accidente",
            "province": "BIZKAIA",
            "road": "A-8",
            "startDate": "2026-12-15T09:15:00+01:00",
            "latitude": 43.263,
            "longitude": -2.935,
        },
        {
            "incidenceId": "INC-WORKS-2",
            "incidenceType": "Obras",
            "province": "BIZKAIA",
            "road": "BI-626",
            "latitude": 43.29,
            "longitude": -2.91,
        },
        {
            "incidenceId": "INC-RURAL-3",
            "incidenceType": "Seguridad vial",
            "province": "ARABA",
            "road": "N-1",
            "latitude": 42.84,
            "longitude": -2.67,
        },
        {
            "incidenceId": "INC-ERR-4",
            "incidenceType": "Retención",
            "province": "GIPUZKOA",
            "road": "AP-8",
            "latitude": 43.31,
            "longitude": -1.98,
        },
        {
            "incidenceId": "INC-NOGPS-5",
            "incidenceType": "Accidente",
            "province": "BIZKAIA",
            "road": "A-8",
        },
    ]

    traffic_client = MagicMock()
    traffic_client.fetch_incidences_by_date.return_value = sample_incidences

    jpg_b64 = base64.b64encode(b"\xff\xd8\xff\xe0MOCKJPEG").decode("ascii")

    def _fake_get(url, params=None, timeout=20):
        lat = float(params["lat"])
        resp = MagicMock()
        if abs(lat - 43.263) < 0.01:
            resp.raise_for_status.return_value = None
            resp.json.return_value = {
                "found": True,
                "camera_id": "1_99",
                "camera_name": "DOMO BASAURO",
                "distance_km": 0.42,
                "yolo": {"vehicle_count": 7, "cars": 6, "heavy_vehicles": 1},
                "labels": {
                    "trafico": "Moderado (7 vehiculos)",
                    "luz": "Dia",
                    "visibilidad": "Buena",
                },
                "original_image_b64": jpg_b64,
                "annotated_image_b64": jpg_b64,
            }
            return resp
        if abs(lat - 42.84) < 0.01:
            resp.raise_for_status.return_value = None
            resp.json.return_value = {
                "found": False,
                "reason": "Sin camara a menos de 3.0 km",
            }
            return resp
        raise RuntimeError("Transient timeout")

    monkeypatch.setattr(snap_mod.requests, "get", _fake_get)

    service = SnapshotCaptureService(
        settings=Settings(telegram_bot_token="", telegram_chat_id="", alert_webhook_url=""),
        engine=engine,
        s3_client=s3,
        traffic_client=traffic_client,
    )
    summary = service.capture_new_incidences(max_km=3.0, retention_days=30)

    assert summary["fetched"] == 5
    assert summary["eligible"] == 3  # Excludes Obras and no-GPS Accidente
    assert summary["already_seen"] == 0
    assert summary["captured"] == 1
    assert summary["no_camera"] == 1
    assert summary["errors"] == 1

    s3.create_bucket.assert_called_once_with(Bucket="cctv-snapshots")
    s3.put_bucket_lifecycle_configuration.assert_called_once()
    assert s3.put_object.call_count == 2  # orig + yolo JPEGs for INC-ACC-1

    with engine.connect() as conn:
        rows = (
            conn.execute(
                text(
                    "SELECT incidence_id, status, vehicle_count, original_s3_uri "
                    "FROM dw.incidence_snapshots ORDER BY incidence_id"
                )
            )
            .mappings()
            .all()
        )
    by_id = {r["incidence_id"]: dict(r) for r in rows}
    assert set(by_id.keys()) == {"INC-ACC-1", "INC-RURAL-3"}
    assert by_id["INC-ACC-1"]["status"] == "captured"
    assert by_id["INC-ACC-1"]["vehicle_count"] == 7
    assert by_id["INC-ACC-1"]["original_s3_uri"].startswith("s3://cctv-snapshots/")
    assert by_id["INC-RURAL-3"]["status"] == "no_camera"

    # Second run skips already captured & no_camera, and retries only INC-ERR-4
    summary_2 = service.capture_new_incidences(max_km=3.0, retention_days=30)
    assert summary_2["already_seen"] == 2
    assert summary_2["attempted"] == 1
    assert summary_2["errors"] == 1


def test_capture_high_impact_roadwork_and_option2_alert(monkeypatch) -> None:
    engine = _sqlite_dw_engine()
    s3 = _mock_s3()
    jpg_b64 = base64.b64encode(b"\xff\xd8\xff\xe0MOCKJPEG").decode("ascii")

    sample_incidences = [
        {
            "incidenceId": "INC-OBRA-MEDIA",
            "incidenceType": "Obras",
            "incidenceLevel": "Amarillo",
            "province": "BIZKAIA",
            "road": "BI-637",
            "cityTown": "Leioa",
            "startDate": "2026-12-15T11:30:00",
            "latitude": 43.321,
            "longitude": -2.994,
        },
        {
            "incidenceId": "INC-ACC-NOCAM",
            "incidenceType": "Accidente",
            "province": "ARABA",
            "road": "N-1",
            "latitude": 42.84,
            "longitude": -2.67,
        },
        {
            "incidenceId": "INC-OBRA-BAJA",
            "incidenceType": "Obras",
            "incidenceLevel": "Blanco",
            "province": "BIZKAIA",
            "road": "A-8",
            "latitude": 43.250,
            "longitude": -2.950,
        },
    ]

    traffic_client = MagicMock()
    traffic_client.fetch_incidences_by_date.return_value = sample_incidences

    def _fake_get(url, params=None, timeout=20):
        lat = float(params["lat"])
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        if abs(lat - 42.84) < 0.01:
            resp.json.return_value = {"found": False, "reason": "Sin camara a menos de 3.0 km"}
            return resp
        resp.json.return_value = {
            "found": True,
            "camera_id": "303",
            "camera_name": "Entrada Tunel Leioa",
            "distance_km": 0.63,
            "yolo": {"vehicle_count": 9, "cars": 7, "heavy_vehicles": 2},
            "labels": {"trafico": "Denso", "luz": "Dia", "visibilidad": "Buena"},
            "original_image_b64": jpg_b64,
            "annotated_image_b64": jpg_b64,
        }
        return resp

    def _fake_post(url, json=None, timeout=5):
        resp = MagicMock()
        resp.ok = True
        resp.json.return_value = {
            "predicted_severity": "MEDIA",
            "confidence": 0.72,
            "explanation": [{"feature": "Causa reportada", "value": "Obras", "impact": 0.14}],
        }
        return resp

    monkeypatch.setattr(snap_mod.requests, "get", _fake_get)
    monkeypatch.setattr(snap_mod.requests, "post", _fake_post)

    notifier = MagicMock()
    notifier.has_telegram = True
    notifier.has_webhook = False
    notifier.notify_new_incidence.return_value = {"sent": True, "channels": ["telegram"]}

    cfg = Settings(
        telegram_bot_token="123:TOK",
        telegram_chat_id="999",
        alert_high_severity_congestions=True,
        alert_min_yolo_vehicles=6,
    )
    service = SnapshotCaptureService(
        settings=cfg,
        engine=engine,
        s3_client=s3,
        traffic_client=traffic_client,
        notifier=notifier,
    )
    summary = service.capture_new_incidences(max_km=3.0, retention_days=30)

    assert summary["eligible"] == 2  # Amarillo Obras + Accidente; skips Blanco Obras
    assert summary["captured"] == 1
    assert summary["no_camera"] == 1
    assert summary["notified"] == 1
    notifier.notify_new_incidence.assert_called_once()
    ctx_arg = notifier.notify_new_incidence.call_args[0][0]
    assert ctx_arg["incidence_id"] == "INC-OBRA-MEDIA"
    assert ctx_arg["vehicle_count"] == 9
    assert ctx_arg["official_severity"] == "MEDIA"
    assert ctx_arg["raw_start_date"] == "2026-12-15T11:30:00"
    assert ctx_arg["captured_at"] is not None
