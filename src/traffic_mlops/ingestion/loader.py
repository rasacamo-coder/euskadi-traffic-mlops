"""Load raw traffic incidences to MinIO (Data Lake) and PostgreSQL (Data Warehouse)."""

from __future__ import annotations

import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from typing import Any

import boto3
import pandas as pd
from botocore.exceptions import ClientError
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from traffic_mlops.config import Settings, get_settings
from traffic_mlops.features.preprocessing import normalize_province, normalize_raw_record
from traffic_mlops.ingestion.api_client import EuskadiTrafficClient
from traffic_mlops.ingestion.weather_client import PROVINCE_CENTROIDS, OpenMeteoClient

logger = logging.getLogger(__name__)

WEATHER_DDL = """
CREATE TABLE IF NOT EXISTS dw.weather_observations (
    province        TEXT NOT NULL,
    obs_date        DATE NOT NULL,
    hour            INTEGER NOT NULL,
    temp_c          DOUBLE PRECISION,
    precip_mm       DOUBLE PRECISION,
    precip_3h_mm    DOUBLE PRECISION,
    wind_gust_kmh   DOUBLE PRECISION,
    weather_code    INTEGER,
    source          TEXT DEFAULT 'open_meteo',
    ingested_at     TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    PRIMARY KEY (province, obs_date, hour)
);
"""


class TrafficDataLoader:
    """Coordinates raw archival in MinIO and cleaned upserts in PostgreSQL."""

    def __init__(self, settings: Settings | None = None, engine: Engine | None = None) -> None:
        self.settings = settings or get_settings()
        self._engine: Engine | None = engine
        self._s3_client: Any = None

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

    def ensure_bucket(self, bucket_name: str) -> None:
        try:
            self.s3_client.head_bucket(Bucket=bucket_name)
        except ClientError:
            self.s3_client.create_bucket(Bucket=bucket_name)
            logger.info("Created MinIO bucket: %s", bucket_name)

    def upload_raw_json(self, target_date: date, records: list[dict[str, Any]]) -> str:
        """Archive daily raw JSON records in MinIO under dt=YYYY-MM-DD/incidences.json."""
        bucket = self.settings.minio_bucket_raw
        self.ensure_bucket(bucket)
        key = f"dt={target_date.isoformat()}/incidences.json"
        body = json.dumps(
            {"date": target_date.isoformat(), "count": len(records), "incidences": records},
            ensure_ascii=False,
        ).encode("utf-8")
        self.s3_client.put_object(
            Bucket=bucket,
            Key=key,
            Body=body,
            ContentType="application/json",
        )
        uri = f"s3://{bucket}/{key}"
        logger.info("Uploaded %s raw records to %s", len(records), uri)
        return uri

    def upsert_incidences(self, target_date: date, raw_records: list[dict[str, Any]]) -> int:
        """Clean, deduplicate, and upsert incidences into dw.traffic_incidences."""
        raw_date_str = target_date.isoformat()
        cleaned_by_id: dict[str, dict[str, Any]] = {}
        for rec in raw_records:
            row = normalize_raw_record(rec, raw_date=raw_date_str)
            if row["incidence_id"]:
                cleaned_by_id[row["incidence_id"]] = row

        rows = list(cleaned_by_id.values())
        if not rows:
            logger.info("No valid rows to upsert for %s", raw_date_str)
            return 0

        upsert_sql = text(
            """
            INSERT INTO dw.traffic_incidences (
                incidence_id, source_id, incidence_type, autonomous_region,
                province, cause, city_town, start_date, end_date,
                pk_start, pk_end, direction, incidence_name, incidence_level,
                road, latitude, longitude, severity_label, raw_date, ingested_at
            ) VALUES (
                :incidence_id, :source_id, :incidence_type, :autonomous_region,
                :province, :cause, :city_town, :start_date, :end_date,
                :pk_start, :pk_end, :direction, :incidence_name, :incidence_level,
                :road, :latitude, :longitude, :severity_label, :raw_date, NOW()
            )
            ON CONFLICT (incidence_id) DO UPDATE SET
                incidence_type   = EXCLUDED.incidence_type,
                province         = EXCLUDED.province,
                cause            = EXCLUDED.cause,
                city_town        = EXCLUDED.city_town,
                start_date       = COALESCE(EXCLUDED.start_date, dw.traffic_incidences.start_date),
                end_date         = COALESCE(EXCLUDED.end_date, dw.traffic_incidences.end_date),
                pk_start         = EXCLUDED.pk_start,
                pk_end           = EXCLUDED.pk_end,
                direction        = EXCLUDED.direction,
                incidence_level  = COALESCE(
                    EXCLUDED.incidence_level, dw.traffic_incidences.incidence_level
                ),
                road             = EXCLUDED.road,
                latitude         = EXCLUDED.latitude,
                longitude        = EXCLUDED.longitude,
                severity_label   = COALESCE(
                    EXCLUDED.severity_label, dw.traffic_incidences.severity_label
                ),
                ingested_at      = NOW()
            """
        )

        with self.engine.begin() as conn:
            conn.execute(upsert_sql, rows)

        logger.info(
            "Upserted %s cleaned incidences for %s into PostgreSQL", len(rows), raw_date_str
        )
        return len(rows)

    def ingest_date(
        self,
        target_date: date,
        client: EuskadiTrafficClient | None = None,
        max_pages: int | None = None,
        skip_minio: bool = False,
    ) -> dict[str, Any]:
        """Run full daily ingestion: Open Data Euskadi API -> MinIO -> PostgreSQL."""
        api_client = client or EuskadiTrafficClient()
        records = api_client.fetch_incidences_by_date(target_date, max_pages=max_pages)
        s3_uri = None if skip_minio else self.upload_raw_json(target_date, records)
        upserted = self.upsert_incidences(target_date, records)
        return {
            "date": target_date.isoformat(),
            "fetched": len(records),
            "upserted": upserted,
            "s3_uri": s3_uri,
        }

    def get_existing_dates(self) -> set[date]:
        """Return calendar dates already present in dw.traffic_incidences."""
        query = text("SELECT DISTINCT raw_date FROM dw.traffic_incidences")
        with self.engine.connect() as conn:
            return {row[0] for row in conn.execute(query).fetchall() if row[0] is not None}

    def backfill_last_n_days(
        self,
        days: int = 14,
        end_date: date | None = None,
        max_pages_per_day: int | None = 15,
        workers: int = 4,
        skip_existing_days: bool = False,
    ) -> list[dict[str, Any]]:
        """Backfill the last N days into MinIO & PostgreSQL with gentle concurrency."""
        end = end_date or date.today()
        start = end - timedelta(days=max(days - 1, 0))
        target_dates = [start + timedelta(days=i) for i in range((end - start).days + 1)]

        if skip_existing_days:
            existing = self.get_existing_dates()
            skipped = [d for d in target_dates if d in existing]
            target_dates = [d for d in target_dates if d not in existing]
            logger.info(
                "Skipping %s dates already present in PostgreSQL; %s dates remaining.",
                len(skipped),
                len(target_dates),
            )

        if not target_dates:
            return []

        if workers <= 1 or len(target_dates) == 1:
            client = EuskadiTrafficClient()
            return [
                self.ingest_date(d, client=client, max_pages=max_pages_per_day)
                for d in target_dates
            ]

        self.ensure_bucket(self.settings.minio_bucket_raw)
        db_lock = threading.Lock()
        summaries: list[dict[str, Any]] = []

        def _process_one(d: date) -> dict[str, Any]:
            api_client = EuskadiTrafficClient()
            records = api_client.fetch_incidences_by_date(d, max_pages=max_pages_per_day)
            s3_uri = self.upload_raw_json(d, records)
            with db_lock:
                upserted = self.upsert_incidences(d, records)
            return {
                "date": d.isoformat(),
                "fetched": len(records),
                "upserted": upserted,
                "s3_uri": s3_uri,
            }

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_process_one, d): d for d in target_dates}
            for future in as_completed(futures):
                summaries.append(future.result())

        summaries.sort(key=lambda item: item["date"])
        return summaries

    def load_labeled_dataframe(
        self,
        lookback_days: int | None = None,
        exclude_routine_passes: bool = True,
        unplanned_only: bool = False,
    ) -> pd.DataFrame:
        """Read labeled traffic incidences from PostgreSQL for training/monitoring."""
        conditions = ["severity_label IS NOT NULL"]
        params: dict[str, Any] = {}
        if unplanned_only:
            conditions.append(
                "incidence_type IN ('Accidente', 'Seguridad vial', 'Meteorológica', 'Retención')"
            )
        elif exclude_routine_passes:
            conditions.append(
                "incidence_type NOT IN ('Puertos de montaña', 'Vialidad invernal tramos')"
            )
        if lookback_days is not None:
            conditions.append("raw_date >= CURRENT_DATE - :lookback_days")
            params["lookback_days"] = int(lookback_days)

        where_clause = "WHERE " + " AND ".join(conditions)
        query = text(
            f"""
            SELECT
                incidence_id, incidence_type, province, cause, city_town,
                start_date, pk_start, pk_end, direction, road,
                latitude, longitude, incidence_level, severity_label, raw_date
            FROM dw.traffic_incidences
            {where_clause}
            ORDER BY COALESCE(start_date, raw_date::timestamp with time zone) ASC
            """
        )
        with self.engine.connect() as conn:
            result = conn.execute(query, params)
            rows = result.mappings().all()
            if not rows:
                return pd.DataFrame(columns=list(result.keys()))
            return pd.DataFrame([dict(r) for r in rows])

    def ensure_weather_table(self) -> None:
        with self.engine.begin() as conn:
            conn.execute(text(WEATHER_DDL))

    def ingest_weather_range(self, start_date: date, end_date: date) -> int:
        """Fetch and upsert Open-Meteo hourly weather for the 3 Basque provinces."""
        self.ensure_weather_table()
        client = OpenMeteoClient(self.settings)
        rows: list[dict[str, Any]] = []
        for prov in PROVINCE_CENTROIDS:
            rows.extend(client.fetch_province_weather(prov, start_date, end_date))
        if not rows:
            return 0

        sql = text(
            """
            INSERT INTO dw.weather_observations (
                province, obs_date, hour, temp_c, precip_mm, precip_3h_mm,
                wind_gust_kmh, weather_code, source, ingested_at
            ) VALUES (
                :province, :obs_date, :hour, :temp_c, :precip_mm, :precip_3h_mm,
                :wind_gust_kmh, :weather_code, :source, NOW()
            )
            ON CONFLICT (province, obs_date, hour) DO UPDATE SET
                temp_c        = EXCLUDED.temp_c,
                precip_mm     = EXCLUDED.precip_mm,
                precip_3h_mm  = EXCLUDED.precip_3h_mm,
                wind_gust_kmh = EXCLUDED.wind_gust_kmh,
                weather_code  = EXCLUDED.weather_code,
                ingested_at   = NOW()
            """
        )
        with self.engine.begin() as conn:
            conn.execute(sql, rows)
        logger.info("Upserted %s hourly weather rows into dw.weather_observations", len(rows))
        return len(rows)

    def load_enriched_labeled_dataframe(
        self,
        lookback_days: int | None = 45,
        exclude_routine_passes: bool = True,
        unplanned_only: bool = False,
    ) -> pd.DataFrame:
        """Load labeled incidences enriched with hourly provincial weather."""
        inc_df = self.load_labeled_dataframe(
            lookback_days=lookback_days,
            exclude_routine_passes=exclude_routine_passes,
            unplanned_only=unplanned_only,
        )
        if inc_df.empty:
            return inc_df

        self.ensure_weather_table()
        weather_filter = (
            "WHERE obs_date >= CURRENT_DATE - :lookback_days" if lookback_days is not None else ""
        )
        params = {"lookback_days": int(lookback_days)} if lookback_days is not None else {}
        with self.engine.connect() as conn:
            res = conn.execute(
                text(
                    f"SELECT province, obs_date, hour, temp_c, precip_mm, "
                    f"precip_3h_mm, wind_gust_kmh FROM dw.weather_observations {weather_filter}"
                ),
                params,
            )
            w_rows = res.mappings().all()

        out = inc_df.copy()
        if w_rows:
            weather_df = pd.DataFrame([dict(r) for r in w_rows])
            weather_df["province"] = weather_df["province"].map(normalize_province)
            weather_df["obs_date"] = pd.to_datetime(weather_df["obs_date"]).dt.date
            weather_df["hour"] = weather_df["hour"].astype(int)

            out["province"] = out["province"].map(normalize_province)
            out["_obs_date"] = pd.to_datetime(out["raw_date"], errors="coerce").dt.date
            if "start_date" in out.columns and out["start_date"].notna().any():
                ts = pd.to_datetime(out["start_date"], errors="coerce", utc=True)
                out["_hour"] = ts.dt.hour.fillna(12).astype(int)
            else:
                out["_hour"] = 12

            out = out.merge(
                weather_df,
                how="left",
                left_on=["province", "_obs_date", "_hour"],
                right_on=["province", "obs_date", "hour"],
            ).drop(columns=["_obs_date", "_hour", "obs_date", "hour"], errors="ignore")

        from traffic_mlops.ingestion.osm_loader import OSMRoadIndex

        osm_index = OSMRoadIndex.from_engine(self.engine)
        if osm_index is not None:
            out = osm_index.enrich_dataframe(out)
        return out

    def lookup_online_weather(self, province: str, hour: int) -> dict[str, float]:
        """Fast (<5 ms) provincial hourly weather lookup for online FastAPI inference."""
        norm_prov = normalize_province(province)
        yesterday = date.today() - timedelta(days=1)
        with self.engine.connect() as conn:
            res = conn.execute(
                text(
                    """
                    SELECT temp_c, precip_mm, precip_3h_mm, wind_gust_kmh
                    FROM dw.weather_observations
                    WHERE province = :province AND obs_date >= :min_date AND hour = :hour
                    ORDER BY obs_date DESC
                    LIMIT 1
                    """
                ),
                {"province": norm_prov, "min_date": yesterday, "hour": int(hour)},
            )
            row = res.mappings().first()
        if not row:
            return {}
        return {
            k: float(row[k])
            for k in ("temp_c", "precip_mm", "precip_3h_mm", "wind_gust_kmh")
            if row[k] is not None
        }
