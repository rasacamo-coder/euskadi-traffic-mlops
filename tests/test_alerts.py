"""Security and behavior tests for outbound-only incident notifications."""

from __future__ import annotations

import logging
from unittest.mock import MagicMock

from traffic_mlops.config import Settings
from traffic_mlops.notifications import alerts as alerts_mod
from traffic_mlops.notifications.alerts import AlertNotifier, is_allowed_webhook_url, redact_secrets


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
    )
    notifier_on = AlertNotifier(cfg)
    skipped = notifier_on.notify_new_incidence({"incidence_type": "Obras", "road": "BI-626"})
    assert skipped == {"sent": False, "reason": "filtered_type"}

    calls: list[dict] = []

    def _fake_post(url, **kwargs):
        calls.append({"url": url, **kwargs})
        r = MagicMock()
        r.raise_for_status.return_value = None
        return r

    monkeypatch.setattr(alerts_mod.requests, "post", _fake_post)
    sent = notifier_on.notify_new_incidence(
        {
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
        },
        yolo_jpeg_bytes=b"\xff\xd8\xff\xe0JPEG",
    )
    assert sent["sent"] is True
    assert sent["channels"] == ["telegram"]
    assert len(calls) == 1
    assert calls[0]["url"].endswith("/sendPhoto")
    assert "Bomberos Artaza" in calls[0]["data"]["caption"]
    assert "Factor clave (XAI): Causa reportada: Alcance" in calls[0]["data"]["caption"]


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
            {"incidence_type": "Accidente", "road": "A-8", "province": "BIZKAIA"}
        )

    assert res["sent"] is False
    assert secret_token not in caplog.text
    assert all(secret_token not in err for err in res["errors"])
