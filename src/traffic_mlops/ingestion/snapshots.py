"""First-seen (t0) CCTV snapshot capture for newly created unplanned traffic incidences."""

from __future__ import annotations

import argparse
import base64
import json
import logging
import re
from datetime import UTC, date, datetime
from typing import Any

import boto3
import pandas as pd
import requests
from botocore.exceptions import ClientError
from sqlalchemy import bindparam, create_engine, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError

from traffic_mlops.config import Settings, get_settings
from traffic_mlops.features.preprocessing import (
    UNPLANNED_INCIDENCE_TYPES,
    clean_coordinates,
    normalize_incidence_type,
    normalize_province,
    normalize_road,
    normalize_severity_level,
)
from traffic_mlops.ingestion.api_client import EuskadiTrafficClient

_ROUTINE_SNAPSHOT_EXCLUDED = {"Puertos de montaña", "Vialidad invernal tramos"}

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")

_UPSERT_SNAPSHOT_SQL = text(
    """
    INSERT INTO dw.incidence_snapshots (
        incidence_id, captured_at, incidence_start, incidence_type, province, road,
        camera_id, camera_name, distance_km, status,
        vehicle_count, cars, heavy_vehicles,
        traffic_label, light_label, visibility_label,
        original_s3_uri, annotated_s3_uri, reason, notified_at
    ) VALUES (
        :incidence_id, :captured_at, :incidence_start, :incidence_type, :province, :road,
        :camera_id, :camera_name, :distance_km, :status,
        :vehicle_count, :cars, :heavy_vehicles,
        :traffic_label, :light_label, :visibility_label,
        :original_s3_uri, :annotated_s3_uri, :reason, :notified_at
    )
    ON CONFLICT (incidence_id) DO UPDATE SET
        captured_at      = EXCLUDED.captured_at,
        camera_id        = EXCLUDED.camera_id,
        camera_name      = EXCLUDED.camera_name,
        distance_km      = EXCLUDED.distance_km,
        status           = EXCLUDED.status,
        vehicle_count    = EXCLUDED.vehicle_count,
        cars             = EXCLUDED.cars,
        heavy_vehicles   = EXCLUDED.heavy_vehicles,
        traffic_label    = EXCLUDED.traffic_label,
        light_label      = EXCLUDED.light_label,
        visibility_label = EXCLUDED.visibility_label,
        original_s3_uri  = EXCLUDED.original_s3_uri,
        annotated_s3_uri = EXCLUDED.annotated_s3_uri,
        reason           = EXCLUDED.reason,
        notified_at      = COALESCE(EXCLUDED.notified_at, dw.incidence_snapshots.notified_at)
    """
)


def _safe_id(raw_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", raw_id).strip("_") or "unknown"


def _parse_start_ts(raw_start: Any) -> datetime | None:
    if not raw_start:
        return None
    ts = pd.to_datetime(raw_start, errors="coerce", utc=True)
    if pd.isna(ts):
        return None
    return ts.to_pydatetime()


class SnapshotCaptureService:
    """Captures initial (t0) YOLO/CCTV frames for unseen incidences in PostgreSQL & MinIO."""

    def __init__(
        self,
        settings: Settings | None = None,
        engine: Engine | None = None,
        s3_client: Any = None,
        traffic_client: EuskadiTrafficClient | None = None,
        notifier: Any = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._engine: Engine | None = engine
        self._owns_engine: bool = engine is None
        self._s3_client: Any = s3_client
        self._traffic_client: EuskadiTrafficClient | None = traffic_client
        self._notifier: Any = notifier

    @property
    def engine(self) -> Engine:
        if self._engine is None:
            self._engine = create_engine(self.settings.dw_sqlalchemy_url, pool_pre_ping=True)
        return self._engine

    @property
    def s3_client(self) -> Any:
        if self._s3_client is None:
            self._s3_client = boto3.client(
                "s3",
                endpoint_url=self.settings.minio_endpoint,
                aws_access_key_id=self.settings.aws_access_key_id,
                aws_secret_access_key=self.settings.aws_secret_access_key,
                region_name=self.settings.aws_default_region,
            )
        return self._s3_client

    @property
    def traffic_client(self) -> EuskadiTrafficClient:
        if self._traffic_client is None:
            self._traffic_client = EuskadiTrafficClient(
                base_url=self.settings.euskadi_traffic_api_url
            )
        return self._traffic_client

    def ensure_snapshots_table(self) -> None:
        """Create dw.incidence_snapshots idempotently if missing (concurrency-safe)."""
        if inspect(self.engine).has_table("incidence_snapshots", schema="dw"):
            if self.engine.dialect.name == "postgresql":
                with self.engine.begin() as conn:
                    conn.execute(
                        text(
                            "ALTER TABLE dw.incidence_snapshots "
                            "ADD COLUMN IF NOT EXISTS notified_at TIMESTAMP WITH TIME ZONE"
                        )
                    )
            return

        ddl_table = """
        CREATE TABLE IF NOT EXISTS dw.incidence_snapshots (
            incidence_id      TEXT PRIMARY KEY,
            captured_at       TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
            incidence_start   TIMESTAMP,
            incidence_type    TEXT NOT NULL,
            province          TEXT NOT NULL,
            road              TEXT,
            camera_id         TEXT,
            camera_name       TEXT,
            distance_km       DOUBLE PRECISION,
            status            TEXT NOT NULL,
            vehicle_count     INTEGER,
            cars              INTEGER,
            heavy_vehicles    INTEGER,
            traffic_label     TEXT,
            light_label       TEXT,
            visibility_label  TEXT,
            original_s3_uri   TEXT,
            annotated_s3_uri  TEXT,
            reason            TEXT,
            notified_at       TIMESTAMP
        )
        """
        if self.engine.dialect.name == "sqlite":
            idx_1 = (
                "CREATE INDEX IF NOT EXISTS dw.idx_incidence_snapshots_captured_at "
                "ON incidence_snapshots (captured_at)"
            )
            idx_2 = (
                "CREATE INDEX IF NOT EXISTS dw.idx_incidence_snapshots_status "
                "ON incidence_snapshots (status)"
            )
        else:
            idx_1 = (
                "CREATE INDEX IF NOT EXISTS idx_incidence_snapshots_captured_at "
                "ON dw.incidence_snapshots (captured_at)"
            )
            idx_2 = (
                "CREATE INDEX IF NOT EXISTS idx_incidence_snapshots_status "
                "ON dw.incidence_snapshots (status)"
            )
        try:
            with self.engine.begin() as conn:
                conn.execute(text(ddl_table))
                conn.execute(text(idx_1))
                conn.execute(text(idx_2))
        except IntegrityError:
            # Concurrent worker created dw.incidence_snapshots between has_table() and DDL
            if not inspect(self.engine).has_table("incidence_snapshots", schema="dw"):
                raise

    def ensure_snapshots_bucket(self, retention_days: int = 30) -> str:
        """Create snapshot bucket and configure object expiration lifecycle."""
        bucket = self.settings.minio_bucket_snapshots
        try:
            self.s3_client.head_bucket(Bucket=bucket)
        except ClientError:
            self.s3_client.create_bucket(Bucket=bucket)

        if retention_days > 0:
            try:
                self.s3_client.put_bucket_lifecycle_configuration(
                    Bucket=bucket,
                    LifecycleConfiguration={
                        "Rules": [
                            {
                                "ID": f"expire-snapshots-{retention_days}d",
                                "Filter": {"Prefix": "snapshots/"},
                                "Status": "Enabled",
                                "Expiration": {"Days": int(retention_days)},
                            }
                        ]
                    },
                )
            except Exception as exc:
                logger.debug("Skipping lifecycle configuration on %s: %s", bucket, exc)
        return bucket

    def get_seen_incidence_ids(self, candidate_ids: list[str]) -> set[str]:
        """Return incidence IDs already processed as captured or no_camera."""
        clean_ids = [cid for cid in candidate_ids if cid]
        if not clean_ids:
            return set()
        query = text(
            """
            SELECT incidence_id
            FROM dw.incidence_snapshots
            WHERE incidence_id IN :ids
              AND status IN ('captured', 'no_camera')
            """
        ).bindparams(bindparam("ids", expanding=True))
        with self.engine.connect() as conn:
            rows = conn.execute(query, {"ids": clean_ids}).scalars().all()
        return {str(r) for r in rows}

    def _upload_b64_jpeg(self, bucket: str, key: str, b64_payload: str | None) -> str | None:
        if not b64_payload:
            return None
        raw_bytes = base64.b64decode(b64_payload)
        self.s3_client.put_object(
            Bucket=bucket,
            Key=key,
            Body=raw_bytes,
            ContentType="image/jpeg",
        )
        return f"s3://{bucket}/{key}"

    def _fetch_live_candidates(self, max_pages: int) -> list[dict[str, Any]]:
        items = self.traffic_client.fetch_incidences_by_date(date.today(), max_pages=max_pages)
        if not items:
            items = self.traffic_client.fetch_current_incidences(max_pages=min(max_pages, 5))

        seen: set[str] = set()
        deduped: list[dict[str, Any]] = []
        for item in items:
            inc_id = str(item.get("incidenceId") or "").strip()
            if not inc_id or inc_id in seen:
                continue
            seen.add(inc_id)
            deduped.append(item)
        return deduped

    def capture_new_incidences(
        self,
        max_pages: int = 35,
        max_km: float = 3.0,
        max_captures_per_run: int = 25,
        unplanned_only: bool = True,
        retention_days: int = 30,
    ) -> dict[str, Any]:
        """Poll active incidences, capture nearest YOLO camera for unseen ones, and store t0."""
        try:
            self.ensure_snapshots_table()
            bucket = self.ensure_snapshots_bucket(retention_days=retention_days)

            raw_items = self._fetch_live_candidates(max_pages=max_pages)
            eligible: list[dict[str, Any]] = []
            for item in raw_items:
                inc_type = normalize_incidence_type(item.get("incidenceType"))
                official_sev = normalize_severity_level(item.get("incidenceLevel"))
                if unplanned_only:
                    is_unplanned = inc_type in UNPLANNED_INCIDENCE_TYPES
                    is_impactful = inc_type not in _ROUTINE_SNAPSHOT_EXCLUDED and official_sev in {
                        "MEDIA",
                        "ALTA",
                    }
                    if not (is_unplanned or is_impactful):
                        continue
                lat, lon = clean_coordinates(item.get("latitude"), item.get("longitude"))
                if pd.isna(lat) or pd.isna(lon):
                    continue
                eligible.append(
                    {
                        "incidence_id": str(item["incidenceId"]).strip(),
                        "incidence_type": inc_type,
                        "province": normalize_province(item.get("province")),
                        "road": normalize_road(item.get("road")),
                        "city_town": item.get("cityTown"),
                        "direction": item.get("direction") or "DESCONOCIDO",
                        "cause": item.get("cause"),
                        "official_severity": official_sev,
                        "official_level": item.get("incidenceLevel"),
                        "incidence_start": _parse_start_ts(item.get("startDate")),
                        "raw_start_date": item.get("startDate"),
                        "lat": float(lat),
                        "lon": float(lon),
                    }
                )

            seen_ids = self.get_seen_incidence_ids([c["incidence_id"] for c in eligible])
            pending = [c for c in eligible if c["incidence_id"] not in seen_ids]
            batch = pending[: max(0, int(max_captures_per_run))]

            from traffic_mlops.notifications.alerts import AlertNotifier, should_send_alert

            notifier = self._notifier or AlertNotifier(self.settings)
            alerts_enabled = notifier.has_telegram or notifier.has_webhook
            datex2_records: list[dict[str, Any]] = []
            osm_index: Any = None
            if alerts_enabled and batch:
                try:
                    from traffic_mlops.ingestion.datex2_client import fetch_live_datex2_situations

                    datex2_records = fetch_live_datex2_situations(self.settings.datex2_dtgv_url)
                except Exception as exc:
                    logger.debug("Skipping DT-GV enrichment on alert: %s", exc)
                try:
                    from traffic_mlops.ingestion.osm_loader import OSMRoadIndex

                    osm_index = OSMRoadIndex.from_engine(self.engine)
                except Exception as exc:
                    logger.debug("Skipping OSM enrichment on alert: %s", exc)

            vision_url = f"{self.settings.vision_api_url.rstrip('/')}/nearest-analyze"
            captured = 0
            no_camera = 0
            errors = 0
            notified = 0
            rows_to_persist: list[dict[str, Any]] = []

            for item in batch:
                now_utc = datetime.now(UTC)
                try:
                    resp = requests.get(
                        vision_url,
                        params={
                            "lat": f"{item['lat']:.5f}",
                            "lon": f"{item['lon']:.5f}",
                            "max_km": f"{max_km:.1f}",
                            "include_images": "true",
                        },
                        timeout=20,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                except Exception as exc:
                    errors += 1
                    logger.warning(
                        "Vision API error capturing t0 snapshot for %s: %s",
                        item["incidence_id"],
                        exc,
                    )
                    continue

                yolo_bytes: bytes | None = None
                if data.get("found"):
                    date_prefix = now_utc.strftime("snapshots/year=%Y/month=%m/day=%d")
                    safe = _safe_id(item["incidence_id"])
                    orig_uri = self._upload_b64_jpeg(
                        bucket, f"{date_prefix}/{safe}_orig.jpg", data.get("original_image_b64")
                    )
                    ann_b64 = data.get("annotated_image_b64")
                    yolo_uri = self._upload_b64_jpeg(
                        bucket, f"{date_prefix}/{safe}_yolo.jpg", ann_b64
                    )
                    if ann_b64:
                        yolo_bytes = base64.b64decode(ann_b64)
                    yolo = data.get("yolo") or {}
                    labels = data.get("labels") or {}
                    row_entry: dict[str, Any] = {
                        "incidence_id": item["incidence_id"],
                        "captured_at": now_utc,
                        "incidence_start": item["incidence_start"],
                        "incidence_type": item["incidence_type"],
                        "province": item["province"],
                        "road": item["road"],
                        "camera_id": data.get("camera_id"),
                        "camera_name": data.get("camera_name"),
                        "distance_km": data.get("distance_km"),
                        "status": "captured",
                        "vehicle_count": int(yolo.get("vehicle_count") or 0),
                        "cars": int(yolo.get("cars") or 0),
                        "heavy_vehicles": int(yolo.get("heavy_vehicles") or 0),
                        "traffic_label": labels.get("trafico"),
                        "light_label": labels.get("luz"),
                        "visibility_label": labels.get("visibilidad"),
                        "original_s3_uri": orig_uri,
                        "annotated_s3_uri": yolo_uri,
                        "reason": None,
                        "notified_at": None,
                    }
                    captured += 1
                else:
                    row_entry = {
                        "incidence_id": item["incidence_id"],
                        "captured_at": now_utc,
                        "incidence_start": item["incidence_start"],
                        "incidence_type": item["incidence_type"],
                        "province": item["province"],
                        "road": item["road"],
                        "camera_id": None,
                        "camera_name": None,
                        "distance_km": None,
                        "status": "no_camera",
                        "vehicle_count": None,
                        "cars": None,
                        "heavy_vehicles": None,
                        "traffic_label": None,
                        "light_label": None,
                        "visibility_label": None,
                        "original_s3_uri": None,
                        "annotated_s3_uri": None,
                        "reason": data.get("reason") or f"No active camera within {max_km:.1f} km",
                        "notified_at": None,
                    }
                    no_camera += 1

                has_valid_image = row_entry.get("status") == "captured" and bool(yolo_bytes)
                if (
                    alerts_enabled
                    and item["incidence_type"] not in _ROUTINE_SNAPSHOT_EXCLUDED
                    and (not self.settings.alert_require_image or has_valid_image)
                ):
                    alert_ctx = {
                        **row_entry,
                        "raw_start_date": item.get("raw_start_date"),
                        "city_town": item.get("city_town"),
                        "cause": item.get("cause"),
                        "direction": item.get("direction"),
                        "official_severity": item.get("official_severity"),
                        "official_level": item.get("official_level"),
                        "lat": item["lat"],
                        "lon": item["lon"],
                    }
                    try:
                        api_base = self.settings.api_base_url.rstrip("/")
                        pred_payload = {
                            "incidence_type": item["incidence_type"],
                            "cause": str(item.get("cause") or "Desconocida"),
                            "province": item["province"],
                            "road": item["road"],
                            "city_town": item.get("city_town"),
                            "direction": str(item.get("direction") or "DESCONOCIDO"),
                            "latitude": item["lat"],
                            "longitude": item["lon"],
                            "start_date": item.get("raw_start_date"),
                            "request_source": "snapshot_alert",
                            "include_explanation": True,
                        }
                        p_resp = requests.post(f"{api_base}/predict", json=pred_payload, timeout=5)
                        if p_resp.ok:
                            p_data = p_resp.json()
                            alert_ctx["predicted_severity"] = p_data.get("predicted_severity")
                            alert_ctx["confidence_pct"] = float(p_data.get("confidence", 0.0)) * 100
                            expl = p_data.get("explanation") or []
                            if expl:
                                f0 = expl[0]
                                alert_ctx["xai_top_factor"] = f"{f0['feature']}: {f0['value']}"
                    except Exception as exc:
                        logger.debug("Snapshot alert FastAPI scoring skipped: %s", exc)

                    will_notify, _ = should_send_alert(alert_ctx, self.settings)
                    if will_notify:
                        if datex2_records:
                            from traffic_mlops.ingestion.datex2_client import (
                                format_datex2_summary_es,
                                match_datex2_to_incidence,
                            )

                            dx_match = match_datex2_to_incidence(
                                item["road"],
                                item["lat"],
                                item["lon"],
                                item["province"],
                                datex2_records,
                            )
                            alert_ctx["datex2_summary"] = format_datex2_summary_es(dx_match)
                        if osm_index is not None:
                            from traffic_mlops.ingestion.osm_loader import format_osm_summary_es

                            osm_match = osm_index.lookup(item["lat"], item["lon"], item["road"])
                            alert_ctx["osm_summary"] = format_osm_summary_es(osm_match)

                        alert_res = notifier.notify_new_incidence(
                            alert_ctx, yolo_jpeg_bytes=yolo_bytes
                        )
                        if alert_res.get("sent"):
                            row_entry["notified_at"] = datetime.now(UTC)
                            notified += 1

                rows_to_persist.append(row_entry)

            if rows_to_persist:
                with self.engine.begin() as conn:
                    conn.execute(_UPSERT_SNAPSHOT_SQL, rows_to_persist)

            summary = {
                "fetched": len(raw_items),
                "eligible": len(eligible),
                "already_seen": len(seen_ids),
                "attempted": len(batch),
                "captured": captured,
                "no_camera": no_camera,
                "notified": notified,
                "errors": errors,
            }
            logger.info("Snapshot capture summary: %s", summary)
            return summary
        finally:
            if self._owns_engine and self._engine is not None:
                self._engine.dispose()
                self._engine = None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Capture first-seen CCTV snapshots for new alerts."
    )
    parser.add_argument("--max-pages", type=int, default=35)
    parser.add_argument("--max-km", type=float, default=3.0)
    parser.add_argument("--max-captures", type=int, default=25)
    parser.add_argument("--include-all-types", action="store_true")
    parser.add_argument("--retention-days", type=int, default=30)
    args = parser.parse_args()

    result = SnapshotCaptureService().capture_new_incidences(
        max_pages=args.max_pages,
        max_km=args.max_km,
        max_captures_per_run=args.max_captures,
        unplanned_only=not args.include_all_types,
        retention_days=args.retention_days,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
