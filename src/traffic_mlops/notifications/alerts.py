"""Outbound-only incident alerts via Telegram Bot API or HTTPS Discord/Slack webhooks."""

from __future__ import annotations

import html
import json
import logging
import math
from datetime import UTC, datetime, timedelta, timezone, tzinfo
from typing import Any
from urllib.parse import quote
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import requests

from traffic_mlops.config import Settings, get_settings

logger = logging.getLogger(__name__)

_ALLOWED_WEBHOOK_PREFIXES = (
    "https://discord.com/api/webhooks/",
    "https://discordapp.com/api/webhooks/",
    "https://hooks.slack.com/services/",
)
_ROUTINE_EXCLUDED_TYPES = {"Puertos de montaña", "Vialidad invernal tramos"}

try:
    _MADRID_TZ: tzinfo = ZoneInfo("Europe/Madrid")
except ZoneInfoNotFoundError:
    _MADRID_TZ = timezone(timedelta(hours=1))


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


def _format_local_ts(raw_val: Any, *, assume_utc: bool = False) -> str | None:
    """Format an ISO string or datetime in Europe/Madrid local wall-clock time."""
    if raw_val is None or raw_val == "":
        return None
    if isinstance(raw_val, datetime):
        dt = raw_val
    else:
        raw_str = str(raw_val).strip()
        if not raw_str:
            return None
        if raw_str.endswith("Z"):
            raw_str = f"{raw_str[:-1]}+00:00"
        try:
            dt = datetime.fromisoformat(raw_str)
        except ValueError:
            return raw_str[:16].replace("T", " ")

    if dt.tzinfo is None:
        if assume_utc:
            dt = dt.replace(tzinfo=UTC).astimezone(_MADRID_TZ)
    else:
        dt = dt.astimezone(_MADRID_TZ)
    return dt.strftime("%d/%m/%Y %H:%M")


def should_send_alert(record: dict[str, Any], settings: Settings) -> tuple[bool, str]:
    """Evaluate Option 2 alert policy: require captured image when enabled."""
    if (
        settings.alert_require_image
        and str(record.get("status") or "").strip().lower() != "captured"
    ):
        return False, "no_camera_image"

    inc_type = str(record.get("incidence_type") or "").strip()
    if inc_type in settings.alert_incidence_type_set:
        return True, "configured_type"

    if (
        settings.alert_high_severity_congestions
        and inc_type
        and inc_type not in _ROUTINE_EXCLUDED_TYPES
    ):
        off_sev = str(record.get("official_severity") or "").strip().upper()
        pred_sev = str(record.get("predicted_severity") or "").strip().upper()
        if off_sev == "ALTA" or pred_sev == "ALTA":
            return True, "high_severity"
        veh = int(record.get("vehicle_count") or 0)
        if str(record.get("status") or "") == "captured" and veh >= int(
            settings.alert_min_yolo_vehicles
        ):
            return True, "visual_congestion"

    return False, "filtered_type"


def _finite_coord(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        coord = float(val)
    except (TypeError, ValueError):
        return None
    return coord if math.isfinite(coord) else None


def format_alert_message(
    record: dict[str, Any],
    frontend_url: str,
    *,
    html_mode: bool = False,
) -> str:
    """Build a concise, neutral Spanish alert body in HTML or plain text (no user PII)."""
    inc_type = str(record.get("incidence_type") or "Incidencia").strip()
    road = str(record.get("road") or "Vía").strip()
    prov = str(record.get("province") or "Euskadi").strip()
    muni = str(record.get("city_town") or "").strip()
    direction = str(record.get("direction") or "").strip()

    place = f"{road} ({prov} · {muni})" if muni and muni != "-" else f"{road} ({prov})"
    if direction and direction not in {"-", "DESCONOCIDO", "NO DISPONIBLE"}:
        place = f"{place} · Sentido {direction}"

    def _esc(val: Any) -> str:
        return html.escape(str(val)) if html_mode else str(val)

    def _lbl(label: str, body: str) -> str:
        return f"<b>{label}:</b> {body}" if html_mode else f"{label}: {body}"

    veh_cnt = int(record.get("vehicle_count") or 0)
    is_captured = str(record.get("status") or "") == "captured"
    if inc_type == "Accidente":
        header = "[Euskadi Traffic MLOps] Nuevo accidente detectado"
    elif is_captured and veh_cnt >= 6:
        header = f"[Euskadi Traffic MLOps] Congestión captada en cámara ({inc_type})"
    else:
        header = f"[Euskadi Traffic MLOps] Alerta de severidad alta ({inc_type})"

    lines = [f"<b>{_esc(header)}</b>" if html_mode else header]
    lines.append(_lbl("Vía", _esc(place)))

    start_raw = (
        record.get("raw_start_date") or record.get("start_date") or record.get("incidence_start")
    )
    start_txt = _format_local_ts(start_raw, assume_utc=False)
    cap_txt = _format_local_ts(record.get("captured_at"), assume_utc=True)
    if start_txt and cap_txt:
        if html_mode:
            lines.append(f"<b>Hora aviso:</b> {_esc(start_txt)} · <b>Foto t0:</b> {_esc(cap_txt)}")
        else:
            lines.append(f"Hora aviso: {start_txt} · Foto t0: {cap_txt}")
    elif start_txt:
        lines.append(_lbl("Hora aviso", _esc(start_txt)))
    elif cap_txt:
        lines.append(_lbl("Foto t0", _esc(cap_txt)))

    cause = str(record.get("cause") or "").strip()
    off_lvl = str(record.get("official_level") or "").strip()
    cause_parts: list[str] = []
    if cause:
        cause_parts.append(_esc(cause))
    if off_lvl and off_lvl.lower() != "sin etiqueta":
        cause_parts.append(f"Nivel oficial: {_esc(off_lvl)}")
    if cause_parts:
        lines.append(_lbl("Causa", " · ".join(cause_parts)))

    if record.get("predicted_severity"):
        conf = record.get("confidence_pct")
        conf_txt = f" ({float(conf):.0f}%)" if conf is not None else ""
        sev_txt = f"{_esc(record['predicted_severity'])}{conf_txt}"
        lines.append(_lbl("Triaje ML (@champion)", sev_txt))
    if record.get("xai_top_factor"):
        lines.append(_lbl("Factor clave (XAI)", _esc(record["xai_top_factor"])))

    if is_captured:
        cam = str(record.get("camera_name") or record.get("camera_id") or "CCTV")
        dist = record.get("distance_km")
        dist_txt = f" (a {dist} km)" if dist is not None else ""
        heavy = int(record.get("heavy_vehicles") or 0)
        heavy_txt = f" (pesados: {heavy})" if heavy > 0 else ""
        dense_txt = (
            (" · <b>Tráfico denso en calzada</b>" if html_mode else " · Tráfico denso en calzada")
            if veh_cnt >= 6
            else ""
        )
        cam_body = f"{_esc(cam)}{_esc(dist_txt)} · {veh_cnt} vehículos YOLO{heavy_txt}{dense_txt}"
        lines.append(_lbl("Cámara (t0)", cam_body))
    else:
        lines.append(_lbl("Cámara (t0)", "sin cámara pública activa en el radio configurado."))

    if record.get("datex2_summary"):
        lines.append(_lbl("Detalle oficial", _esc(record["datex2_summary"])))
    if record.get("osm_summary"):
        lines.append(_lbl("Vía (OSM)", _esc(record["osm_summary"])))

    lat_f = _finite_coord(record.get("lat"))
    lon_f = _finite_coord(record.get("lon"))
    if lat_f is not None and lon_f is not None:
        gps_url = f"https://www.google.com/maps?q={lat_f:.5f},{lon_f:.5f}"
        if html_mode:
            gps_anchor = f'<a href="{html.escape(gps_url)}">Abrir en Google Maps</a>'
            lines.append(_lbl("Ubicación GPS", gps_anchor))
        else:
            lines.append(_lbl("Ubicación GPS", gps_url))

    inc_id = str(record.get("incidence_id") or "").strip()
    base_fe = frontend_url.rstrip("/")
    panel_url = f"{base_fe}/?inc={quote(inc_id)}" if inc_id else base_fe
    if html_mode and panel_url.startswith("https://"):
        panel_body = f'<a href="{html.escape(panel_url)}">{html.escape(panel_url)}</a>'
    else:
        panel_body = _esc(panel_url)
    lines.append(_lbl("Abrir en Centro de Control", panel_body))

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
        """Send an outbound notification for matching incidence rules without exposing secrets."""
        if not self.has_telegram and not self.has_webhook:
            raw_wh = str(self.settings.alert_webhook_url or "").strip()
            if raw_wh and not is_allowed_webhook_url(raw_wh):
                logger.warning("Rejected ALERT_WEBHOOK_URL outside Discord/Slack HTTPS allowlist.")
                return {"sent": False, "reason": "disallowed_webhook_url"}
            return {"sent": False, "reason": "not_configured"}

        allowed, reason = should_send_alert(record, self.settings)
        if not allowed:
            return {"sent": False, "reason": reason}

        if self.settings.alert_require_image and not yolo_jpeg_bytes:
            return {"sent": False, "reason": "no_camera_image"}

        tg_html = format_alert_message(
            record, frontend_url=self.settings.public_frontend_url, html_mode=True
        )
        plain_msg = format_alert_message(
            record, frontend_url=self.settings.public_frontend_url, html_mode=False
        )
        channels_sent: list[str] = []
        errors: list[str] = []
        secrets = self._secrets()

        if self.has_telegram:
            token = self.settings.telegram_bot_token.strip()
            chat_id = self.settings.telegram_chat_id.strip()
            base_tg = f"https://api.telegram.org/bot{token}"
            use_html = len(tg_html) <= 1024
            try:
                if yolo_jpeg_bytes:
                    data_payload: dict[str, Any] = {
                        "chat_id": chat_id,
                        "caption": tg_html if use_html else plain_msg[:1024],
                    }
                    if use_html:
                        data_payload["parse_mode"] = "HTML"
                    resp = requests.post(
                        f"{base_tg}/sendPhoto",
                        data=data_payload,
                        files={"photo": ("snapshot_t0.jpg", yolo_jpeg_bytes, "image/jpeg")},
                        timeout=self.timeout,
                    )
                else:
                    json_payload: dict[str, Any] = {
                        "chat_id": chat_id,
                        "text": tg_html if use_html else plain_msg[:1024],
                        "disable_web_page_preview": True,
                    }
                    if use_html:
                        json_payload["parse_mode"] = "HTML"
                    resp = requests.post(
                        f"{base_tg}/sendMessage",
                        json=json_payload,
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
                        data={"payload_json": json.dumps({"content": plain_msg[:2000]})},
                        files={"file": ("snapshot_t0.jpg", yolo_jpeg_bytes, "image/jpeg")},
                        timeout=self.timeout,
                    )
                else:
                    resp = requests.post(
                        wh_url,
                        json={"text": plain_msg, "content": plain_msg},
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
            "trigger_reason": reason,
        }
