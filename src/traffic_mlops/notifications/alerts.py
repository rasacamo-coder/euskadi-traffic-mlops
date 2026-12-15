"""Outbound-only incident alerts via Telegram Bot API or HTTPS Discord/Slack webhooks."""

from __future__ import annotations

import json
import logging
from typing import Any

import requests

from traffic_mlops.config import Settings, get_settings

logger = logging.getLogger(__name__)

_ALLOWED_WEBHOOK_PREFIXES = (
    "https://discord.com/api/webhooks/",
    "https://discordapp.com/api/webhooks/",
    "https://hooks.slack.com/services/",
)


def is_allowed_webhook_url(url: str | None) -> bool:
    """Allow strictly HTTPS Discord or Slack incoming webhooks to prevent SSRF."""
    clean = str(url or "").strip()
    return any(clean.startswith(prefix) for prefix in _ALLOWED_WEBHOOK_PREFIXES)


def redact_secrets(text: str, secrets: list[str]) -> str:
    """Strip any configured bot tokens or webhook URLs from logs and return metadata."""
    masked = str(text)
    for secret in secrets:
        clean = str(secret or "").strip()
        if clean:
            masked = masked.replace(clean, "***REDACTED***")
    return masked


def format_alert_message(record: dict[str, Any], frontend_url: str) -> str:
    """Build a concise, neutral Spanish alert body (no user PII)."""
    inc_type = str(record.get("incidence_type") or "Incidencia")
    road = str(record.get("road") or "Vía")
    prov = str(record.get("province") or "Euskadi")
    muni = str(record.get("city_town") or "").strip()
    place = f"{road} ({prov} · {muni})" if muni and muni != "-" else f"{road} ({prov})"

    lines = [f"[Euskadi Traffic MLOps] Nuevo aviso: {inc_type} en {place}"]
    if record.get("cause"):
        lines.append(f"Causa: {record['cause']}")
    if record.get("predicted_severity"):
        conf = record.get("confidence_pct")
        conf_txt = f" ({conf:.0f}%)" if conf is not None else ""
        lines.append(f"Severidad estimada: {record['predicted_severity']}{conf_txt}")
    if record.get("xai_top_factor"):
        lines.append(f"Factor clave (XAI): {record['xai_top_factor']}")
    if record.get("datex2_summary"):
        lines.append(f"Detalle oficial: {record['datex2_summary']}")
    if record.get("osm_summary"):
        lines.append(f"Vía (OSM): {record['osm_summary']}")

    status = str(record.get("status") or "")
    if status == "captured":
        cam = str(record.get("camera_name") or record.get("camera_id") or "CCTV")
        dist = record.get("distance_km")
        veh = record.get("vehicle_count")
        lines.append(f"Foto inicial (t0) capturada: {cam} ({dist} km) · Vehículos YOLO: {veh}")
    else:
        lines.append("Foto t0: sin cámara pública activa en el radio configurado.")

    lines.append(f"Panel: {frontend_url.rstrip('/')}")
    return "\n".join(lines)


class AlertNotifier:
    """Strictly one-way HTTPS alert dispatcher; disabled automatically when unconfigured."""

    def __init__(self, settings: Settings | None = None, timeout: int = 12) -> None:
        self.settings = settings or get_settings()
        self.timeout = timeout

    def _secrets(self) -> list[str]:
        return [
            self.settings.telegram_bot_token,
            self.settings.alert_webhook_url,
        ]

    @property
    def has_telegram(self) -> bool:
        return bool(
            str(self.settings.telegram_bot_token or "").strip()
            and str(self.settings.telegram_chat_id or "").strip()
        )

    @property
    def has_webhook(self) -> bool:
        return is_allowed_webhook_url(self.settings.alert_webhook_url)

    def notify_new_incidence(
        self,
        record: dict[str, Any],
        yolo_jpeg_bytes: bytes | None = None,
    ) -> dict[str, Any]:
        """Send an outbound notification for matching incidence types without exposing secrets."""
        inc_type = str(record.get("incidence_type") or "")
        if inc_type not in self.settings.alert_incidence_type_set:
            return {"sent": False, "reason": "filtered_type"}

        if not self.has_telegram and not self.has_webhook:
            raw_wh = str(self.settings.alert_webhook_url or "").strip()
            if raw_wh and not is_allowed_webhook_url(raw_wh):
                logger.warning("Rejected ALERT_WEBHOOK_URL outside Discord/Slack HTTPS allowlist.")
                return {"sent": False, "reason": "disallowed_webhook_url"}
            return {"sent": False, "reason": "not_configured"}

        message = format_alert_message(record, frontend_url=self.settings.public_frontend_url)
        channels_sent: list[str] = []
        errors: list[str] = []
        secrets = self._secrets()

        if self.has_telegram:
            token = self.settings.telegram_bot_token.strip()
            chat_id = self.settings.telegram_chat_id.strip()
            base_tg = f"https://api.telegram.org/bot{token}"
            try:
                if yolo_jpeg_bytes:
                    resp = requests.post(
                        f"{base_tg}/sendPhoto",
                        data={"chat_id": chat_id, "caption": message[:1024]},
                        files={"photo": ("snapshot_t0.jpg", yolo_jpeg_bytes, "image/jpeg")},
                        timeout=self.timeout,
                    )
                else:
                    resp = requests.post(
                        f"{base_tg}/sendMessage",
                        json={"chat_id": chat_id, "text": message},
                        timeout=self.timeout,
                    )
                resp.raise_for_status()
                channels_sent.append("telegram")
            except Exception as exc:
                safe_err = redact_secrets(str(exc), secrets)
                logger.warning("Telegram alert delivery failed: %s", safe_err)
                errors.append(f"telegram: {safe_err}")

        if self.has_webhook:
            wh_url = self.settings.alert_webhook_url.strip()
            try:
                if "discord" in wh_url and yolo_jpeg_bytes:
                    resp = requests.post(
                        wh_url,
                        data={"payload_json": json.dumps({"content": message[:2000]})},
                        files={"file": ("snapshot_t0.jpg", yolo_jpeg_bytes, "image/jpeg")},
                        timeout=self.timeout,
                    )
                else:
                    resp = requests.post(
                        wh_url,
                        json={"text": message, "content": message},
                        timeout=self.timeout,
                    )
                resp.raise_for_status()
                channels_sent.append("webhook")
            except Exception as exc:
                safe_err = redact_secrets(str(exc), secrets)
                logger.warning("Webhook alert delivery failed: %s", safe_err)
                errors.append(f"webhook: {safe_err}")

        return {
            "sent": bool(channels_sent),
            "channels": channels_sent,
            "errors": errors,
        }
