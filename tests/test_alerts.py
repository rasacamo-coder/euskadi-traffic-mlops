"""Security and behavior tests for outbound-only incident notifications."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from unittest.mock import MagicMock

from traffic_mlops.config import Settings
from traffic_mlops.notifications import alerts as alerts_mod
from traffic_mlops.notifications.alerts import (
    AlertNotifier,
    format_alert_message,
    is_allowed_webhook_url,
    redact_secrets,
    should_send_alert,
)


def test_alert_security_allowlist_and_secret_redaction() -> None:
    assert is_allowed_webhook_url("https://discord.com/api/webhooks/123/abc") is True
    assert is_allowed_webhook_url("https://hooks.slack.com/services/T0/B0/XX") is True
    assert is_allowed_webhook_url("http://169.254.169.254/latest/meta-data") is False
    assert is_allowed_webhook_url("https://evil.example.com/hook") is False

    masked = redact_secrets(
        "Failed POST https://api.telegram.org/botSECRET_TOK_999/sendMessage",
        ["SECRET_TOK_999"],
    )
    assert "SECRET_TOK_999" not in masked
    assert "***REDACTED***" in masked


def test_should_send_alert_option2_rules() -> None:
    cfg = Settings(
        telegram_bot_token="123:ABC",
        telegram_chat_id="456",
        alert_incidence_types="Accidente",
        alert_high_severity_congestions=True,
        alert_min_yolo_vehicles=6,
        alert_require_image=True,
    )
    assert should_send_alert({"incidence_type": "Accidente", "status": "no_camera"}, cfg) == (
        False,
        "no_camera_image",
    )
    assert should_send_alert({"incidence_type": "Accidente", "status": "captured"}, cfg) == (
        True,
        "configured_type",
    )
    assert should_send_alert(
        {
            "incidence_type": "Obras",
            "official_severity": "BAJA",
            "predicted_severity": "BAJA",
            "status": "captured",
            "vehicle_count": 2,
        },
        cfg,
    ) == (False, "filtered_type")
    assert should_send_alert(
        {
            "incidence_type": "Obras",
            "official_severity": "BAJA",
            "predicted_severity": "ALTA",
            "status": "captured",
        },
        cfg,
    ) == (True, "high_severity")
    assert should_send_alert(
        {
            "incidence_type": "Obras",
            "official_severity": "MEDIA",
            "predicted_severity": "MEDIA",
            "status": "captured",
            "vehicle_count": 7,
        },
        cfg,
    ) == (True, "visual_congestion")
    assert should_send_alert(
        {
            "incidence_type": "Puertos de montaña",
            "official_severity": "ALTA",
            "predicted_severity": "ALTA",
            "status": "captured",
        },
        cfg,
    ) == (False, "filtered_type")

    cfg_no_img_req = Settings(
        telegram_bot_token="123:ABC",
        telegram_chat_id="456",
        alert_require_image=False,
    )
    assert should_send_alert(
        {"incidence_type": "Accidente", "status": "no_camera"}, cfg_no_img_req
    ) == (True, "configured_type")


def test_format_alert_message_html_escaping_and_links() -> None:
    msg = format_alert_message(
        {
            "incidence_id": "386751",
            "incidence_type": "Obras",
            "road": "BI-637 & A<8>",
            "province": "BIZKAIA",
            "city_town": "Leioa",
            "direction": "GETXO",
            "cause": "Obras <túnel>",
            "official_level": "Amarillo",
            "predicted_severity": "MEDIA",
            "confidence_pct": 70.0,
            "xai_top_factor": "Causa reportada: Obras",
            "status": "captured",
            "camera_name": "Bomberos Artaza",
            "distance_km": 0.01,
            "vehicle_count": 8,
            "heavy_vehicles": 2,
            "raw_start_date": "2026-12-15T11:47:00",
            "captured_at": datetime(2026, 12, 15, 11, 21, tzinfo=UTC),
            "lat": 43.32123,
            "lon": -2.99456,
        },
        frontend_url="http://localhost:8501/",
        html_mode=True,
    )
    assert "<b>[Euskadi Traffic MLOps] Congestión captada en cámara (Obras)</b>" in msg
    assert "<b>Hora aviso:</b> 15/12/2026 11:47 · <b>Foto t0:</b> 15/12/2026 12:21" in msg
    assert "BI-637 &amp; A&lt;8&gt;" in msg
    assert "Obras &lt;túnel&gt;" in msg
    assert "Tráfico denso en calzada" in msg
    assert 'href="https://www.google.com/maps?q=43.32123,-2.99456"' in msg
    assert "http://localhost:8501/?inc=386751" in msg
    # Localhost URL must not be wrapped inside <a href> so Telegram HTML parser accepts it
    assert 'href="http://localhost' not in msg


def test_notifier_opt_in_and_filtering(monkeypatch) -> None:
    notifier = AlertNotifier(
        Settings(telegram_bot_token="", telegram_chat_id="", alert_webhook_url="")
    )
    res = notifier.notify_new_incidence({"incidence_type": "Accidente", "road": "A-8"})
    assert res == {"sent": False, "reason": "not_configured"}

    cfg = Settings(
        telegram_bot_token="12345:SUPER_SECRET_BOT",
        telegram_chat_id="999000",
        alert_incidence_types="Accidente",
        alert_high_severity_congestions=True,
        alert_min_yolo_vehicles=6,
    )
    notifier_on = AlertNotifier(cfg)
    skipped = notifier_on.notify_new_incidence(
        {
            "incidence_type": "Obras",
            "road": "BI-626",
            "predicted_severity": "BAJA",
            "status": "captured",
        },
        yolo_jpeg_bytes=b"\xff\xd8\xff\xe0JPEG",
    )
    assert skipped == {"sent": False, "reason": "filtered_type"}

    no_img_skipped = notifier_on.notify_new_incidence(
        {"incidence_type": "Accidente", "road": "BI-637", "status": "captured"},
        yolo_jpeg_bytes=None,
    )
    assert no_img_skipped == {"sent": False, "reason": "no_camera_image"}

    calls: list[dict] = []

    def _fake_post(url, **kwargs):
        calls.append({"url": url, **kwargs})
        r = MagicMock()
        r.raise_for_status.return_value = None
        return r

    monkeypatch.setattr(alerts_mod.requests, "post", _fake_post)
    sent = notifier_on.notify_new_incidence(
        {
            "incidence_id": "386751",
            "incidence_type": "Accidente",
            "road": "BI-637",
            "province": "BIZKAIA",
            "city_town": "Leioa",
            "status": "captured",
            "camera_name": "Bomberos Artaza",
            "distance_km": 0.01,
            "vehicle_count": 8,
            "predicted_severity": "ALTA",
            "confidence_pct": 81.0,
            "xai_top_factor": "Causa reportada: Alcance",
            "datex2_summary": "Alcance · tramo afectado: 3.0 km",
            "osm_summary": "Vía rápida · 3 carril(es)",
            "lat": 43.3212,
            "lon": -2.9945,
        },
        yolo_jpeg_bytes=b"\xff\xd8\xff\xe0JPEG",
    )
    assert sent["sent"] is True
    assert sent["channels"] == ["telegram"]
    assert sent["trigger_reason"] == "configured_type"
    assert len(calls) == 1
    assert calls[0]["url"].endswith("/sendPhoto")
    assert calls[0]["data"]["parse_mode"] == "HTML"
    caption = calls[0]["data"]["caption"]
    assert "Bomberos Artaza" in caption
    assert "Causa reportada: Alcance" in caption
    assert "http://localhost:8501/?inc=386751" in caption
    assert "https://www.google.com/maps?q=43.32120,-2.99450" in caption


def test_notifier_never_leaks_token_on_network_error(monkeypatch, caplog) -> None:
    secret_token = "888888:SECRET_KEY_XYZ"
    cfg = Settings(
        telegram_bot_token=secret_token,
        telegram_chat_id="111",
    )
    notifier = AlertNotifier(cfg)

    def _boom(url, **kwargs):
        raise RuntimeError(f"Connection failed for {url}")

    monkeypatch.setattr(alerts_mod.requests, "post", _boom)
    with caplog.at_level(logging.WARNING):
        res = notifier.notify_new_incidence(
            {
                "incidence_type": "Accidente",
                "road": "A-8",
                "province": "BIZKAIA",
                "status": "captured",
            },
            yolo_jpeg_bytes=b"\xff\xd8\xff\xe0JPEG",
        )

    assert res["sent"] is False
    assert res["channels"] == []
    assert secret_token not in caplog.text
    assert all(secret_token not in err for err in res["errors"])
