"""Multimodal Feature Store ingestion, UTM reprojection, and zero-leakage spatial-temporal joins."""

from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from typing import Any

import boto3
import numpy as np
import pandas as pd
import requests
from botocore.exceptions import ClientError
from pyproj import Transformer
from scipy.spatial import cKDTree
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from traffic_mlops.config import Settings, get_settings
from traffic_mlops.features.preprocessing import (
    EUSKADI_LAT_MAX,
    EUSKADI_LAT_MIN,
    EUSKADI_LON_MAX,
    EUSKADI_LON_MIN,
    clean_coordinates,
    normalize_province,
    normalize_road,
    normalize_text,
    safe_float,
)
from traffic_mlops.ingestion.api_client import EuskadiTrafficClient
from traffic_mlops.ingestion.weather_client import PROVINCE_CENTROIDS, OpenMeteoClient
from traffic_mlops.vision.camera_cv import extract_camera_cv_features, haversine_km

logger = logging.getLogger(__name__)

# Active meters verified in Open Data Euskadi with both speedAvg > 0 and totalVehicles > 0
ACTIVE_SPEED_METER_IDS: tuple[str, ...] = (
    "5_492",
    "5_493",
    "5_508",
    "5_520",
    "5_521",
    "5_523",
    "5_526",
    "5_529",
    "5_531",
    "5_532",
    "5_534",
    "5_542",
    "5_546",
    "5_547",
    "5_549",
    "5_551",
    "5_552",
    "5_554",
    "5_557",
    "5_562",
    "5_566",
)

V2_DDL_STATEMENTS = [
    """
    CREATE TABLE IF NOT EXISTS dw.traffic_meters (
        meter_id        TEXT PRIMARY KEY,
        source_id       TEXT,
        meter_code      TEXT,
        description     TEXT,
        province        TEXT,
        municipality    TEXT,
        latitude        DOUBLE PRECISION NOT NULL,
        longitude       DOUBLE PRECISION NOT NULL,
        updated_at      TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS dw.traffic_flows (
        meter_id        TEXT NOT NULL,
        source_id       TEXT,
        flow_date       DATE NOT NULL,
        time_rank       TEXT NOT NULL,
        slot_start_min  INTEGER NOT NULL,
        total_vehicles  INTEGER,
        speed_avg       DOUBLE PRECISION,
        ingested_at     TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
        PRIMARY KEY (meter_id, flow_date, time_rank)
    );
    """,
    (
        "CREATE INDEX IF NOT EXISTS idx_traffic_flows_date_slot "
        "ON dw.traffic_flows (flow_date, slot_start_min);"
    ),
    """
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
    """,
    (
        "CREATE INDEX IF NOT EXISTS idx_weather_obs_date_hour "
        "ON dw.weather_observations (obs_date, hour);"
    ),
    """
    CREATE TABLE IF NOT EXISTS dw.traffic_cameras (
        camera_id       TEXT PRIMARY KEY,
        source_id       TEXT,
        camera_name     TEXT,
        road            TEXT,
        kilometer       DOUBLE PRECISION,
        address         TEXT,
        province        TEXT,
        url_image       TEXT,
        latitude        DOUBLE PRECISION,
        longitude       DOUBLE PRECISION,
        updated_at      TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS dw.camera_cv_features (
        id                        BIGSERIAL PRIMARY KEY,
        camera_id                 TEXT NOT NULL,
        captured_at               TIMESTAMP WITH TIME ZONE NOT NULL,
        cam_brightness_mean       DOUBLE PRECISION,
        cam_contrast_std          DOUBLE PRECISION,
        cam_edge_density          DOUBLE PRECISION,
        cam_fog_visibility_score  DOUBLE PRECISION,
        cam_road_clutter_score    DOUBLE PRECISION,
        cam_vehicle_count         INTEGER,
        cam_heavy_vehicle_count   INTEGER,
        image_width               INTEGER,
        image_height              INTEGER,
        snapshot_s3_uri           TEXT
    );
    """,
    ("ALTER TABLE dw.camera_cv_features ADD COLUMN IF NOT EXISTS cam_vehicle_count INTEGER;"),
    ("ALTER TABLE dw.camera_cv_features ADD COLUMN IF NOT EXISTS cam_heavy_vehicle_count INTEGER;"),
    (
        "CREATE INDEX IF NOT EXISTS idx_camera_cv_cam_time "
        "ON dw.camera_cv_features (camera_id, captured_at DESC);"
    ),
]


@lru_cache(maxsize=1)
def _utm30n_to_wgs84() -> Transformer:
    return Transformer.from_crs("EPSG:25830", "EPSG:4326", always_xy=True)


def reproject_camera_coords(lat_raw: Any, lon_raw: Any) -> tuple[float, float]:
    """Convert raw camera coordinates (WGS84 or UTM EPSG:25830) into valid Euskadi WGS84."""
    lat_f = safe_float(lat_raw)
    lon_f = safe_float(lon_raw)
    if np.isnan(lat_f) or np.isnan(lon_f):
        return float("nan"), float("nan")

    # Bizkaimove (sourceId=2) returns UTM Zone 30N (Y in latitude ~4.79M, X in longitude ~500k)
    if abs(lat_f) > 90.0 or abs(lon_f) > 90.0:
        lon_wgs, lat_wgs = _utm30n_to_wgs84().transform(lon_f, lat_f)
        lat_f, lon_f = float(lat_wgs), float(lon_wgs)

    if EUSKADI_LAT_MIN <= lat_f <= EUSKADI_LAT_MAX and EUSKADI_LON_MIN <= lon_f <= EUSKADI_LON_MAX:
        return round(lat_f, 6), round(lon_f, 6)
    return float("nan"), float("nan")


def parse_kilometer(value: Any) -> float | None:
    """Parse formats like '016+500' or '12.5' into kilometer float."""
    if value is None:
        return None
    raw = str(value).strip().replace(",", ".")
    if not raw:
        return None
    match = re.match(r"^(\d+)\+(\d+)$", raw)
    if match:
        return float(match.group(1)) + float(match.group(2)) / 1000.0
    parsed = safe_float(raw)
    return None if np.isnan(parsed) else parsed


def parse_time_rank_minutes(time_rank: Any) -> int | None:
    """Parse '07:45 - 08:00' or '13:45' into minutes since midnight [0..1439]."""
    if not time_rank:
        return None
    match = re.search(r"(\d{1,2}):(\d{2})", str(time_rank))
    if not match:
        return None
    hh, mm = int(match.group(1)), int(match.group(2))
    if 0 <= hh <= 23 and 0 <= mm <= 59:
        return hh * 60 + mm
    return None


def _infer_province_from_coords(lat: float, lon: float) -> str:
    if np.isnan(lat) or np.isnan(lon):
        return "OTRA"
    best_prov = "OTRA"
    best_dist = float("inf")
    for prov, (plat, plon) in PROVINCE_CENTROIDS.items():
        dist = haversine_km(lat, lon, plat, plon)
        if dist < best_dist:
            best_dist = dist
            best_prov = prov
    return best_prov


def normalize_camera_record(raw: dict[str, Any]) -> dict[str, Any]:
    """Clean one raw /traffic/v1.0/cameras item and reproject UTM coordinates."""
    lat, lon = reproject_camera_coords(raw.get("latitude"), raw.get("longitude"))
    prov_raw = raw.get("province")
    province = normalize_province(prov_raw) if prov_raw else _infer_province_from_coords(lat, lon)
    url_image = str(raw.get("urlImage") or "").strip() or None

    return {
        "camera_id": f"{raw.get('sourceId', '0')}_{raw.get('cameraId', '')}".strip("_"),
        "source_id": str(raw.get("sourceId") or "").strip() or None,
        "camera_name": normalize_text(raw.get("cameraName"), default=""),
        "road": normalize_road(raw.get("road")),
        "kilometer": parse_kilometer(raw.get("kilometer")),
        "address": normalize_text(raw.get("address"), default=""),
        "province": province,
        "url_image": url_image,
        "latitude": None if np.isnan(lat) else lat,
        "longitude": None if np.isnan(lon) else lon,
    }


def normalize_meter_feature(feature: dict[str, Any]) -> dict[str, Any] | None:
    """Clean one GeoJSON Feature from /traffic/v1.0/meters."""
    props = feature.get("properties") or feature
    meter_id = str(props.get("meterId") or "").strip()
    if not meter_id or meter_id == "-1":
        return None
    lat, lon = clean_coordinates(props.get("latitude"), props.get("longitude"))
    if np.isnan(lat) or np.isnan(lon):
        return None
    return {
        "meter_id": f"{props.get('sourceId', '0')}_{meter_id}",
        "source_id": str(props.get("sourceId") or "").strip() or None,
        "meter_code": normalize_text(props.get("meterCode"), default=""),
        "description": normalize_text(props.get("description"), default=""),
        "province": normalize_province(props.get("province")),
        "municipality": normalize_text(props.get("municipality"), default=""),
        "latitude": float(lat),
        "longitude": float(lon),
    }


def normalize_flow_record(raw: dict[str, Any]) -> dict[str, Any] | None:
    """Clean one /traffic/v1.0/flows item, dropping orphan meterId='-1' rows."""
    meter_id = str(raw.get("meterId") or "").strip()
    if not meter_id or meter_id == "-1":
        return None
    flow_date = str(raw.get("meterDate") or "").strip()
    time_rank = str(raw.get("timeRank") or "").strip()
    slot_min = parse_time_rank_minutes(time_rank)
    if not flow_date or slot_min is None:
        return None

    total_veh = safe_float(raw.get("totalVehicles"))
    speed_avg = safe_float(raw.get("speedAvg"))
    return {
        "meter_id": f"{raw.get('sourceId', '0')}_{meter_id}",
        "source_id": str(raw.get("sourceId") or "").strip() or None,
        "flow_date": flow_date,
        "time_rank": time_rank,
        "slot_start_min": int(slot_min),
        "total_vehicles": None if np.isnan(total_veh) else int(total_veh),
        "speed_avg": None if np.isnan(speed_avg) else float(speed_avg),
    }


def enrich_incidences_dataframe(
    incidences_df: pd.DataFrame,
    weather_df: pd.DataFrame | None = None,
    meters_df: pd.DataFrame | None = None,
    flows_df: pd.DataFrame | None = None,
    cameras_df: pd.DataFrame | None = None,
    cv_df: pd.DataFrame | None = None,
    max_sensor_km: float = 5.0,
) -> pd.DataFrame:
    """Join incidences with weather, flows, and camera CV strictly without temporal leakage."""
    df = incidences_df.copy()
    if df.empty:
        return df

    # Prepare normalized province, date, hour, and minute-of-day for joins
    df["_norm_province"] = df["province"].map(normalize_province)
    if "start_date" in df.columns and df["start_date"].notna().any():
        ts = pd.to_datetime(df["start_date"], errors="coerce", utc=True)
    else:
        ts = pd.to_datetime(df["raw_date"], errors="coerce", utc=True)

    fallback_dates = pd.to_datetime(df["raw_date"], errors="coerce").dt.date
    df["_obs_date"] = ts.dt.date.fillna(fallback_dates)
    df["_obs_hour"] = ts.dt.hour.fillna(12).astype(int)
    df["_obs_min"] = (ts.dt.hour.fillna(12) * 60 + ts.dt.minute.fillna(0)).astype(int)
    df["_ts_utc"] = ts

    # 1. Weather join on (province, obs_date, hour)
    weather_cols = ["temp_c", "precip_mm", "precip_3h_mm", "wind_gust_kmh", "weather_code"]
    for col in weather_cols:
        if col not in df.columns:
            df[col] = np.nan

    if weather_df is not None and not weather_df.empty:
        w = weather_df.copy()
        w["_obs_date"] = pd.to_datetime(w["obs_date"], errors="coerce").dt.date
        w["_obs_hour"] = pd.to_numeric(w["hour"], errors="coerce").astype("Int64")
        w_dedup = w.drop_duplicates(subset=["province", "_obs_date", "_obs_hour"])
        merged_w = df[["_norm_province", "_obs_date", "_obs_hour"]].merge(
            w_dedup[["province", "_obs_date", "_obs_hour", *weather_cols]],
            left_on=["_norm_province", "_obs_date", "_obs_hour"],
            right_on=["province", "_obs_date", "_obs_hour"],
            how="left",
        )
        for col in weather_cols:
            df[col] = merged_w[col].values

    # 2. Spatial-temporal Traffic Flows join (strictly slot_start_min <= _obs_min)
    for col in ("nearest_meter_dist_km", "flow_vehicles_15m", "flow_speed_avg"):
        if col not in df.columns:
            df[col] = np.nan

    if (
        meters_df is not None
        and not meters_df.empty
        and flows_df is not None
        and not flows_df.empty
    ):
        valid_meters = meters_df.dropna(subset=["latitude", "longitude"]).reset_index(drop=True)
        if not valid_meters.empty:
            meter_tree = cKDTree(valid_meters[["latitude", "longitude"]].to_numpy())
            f_clean = flows_df.copy()
            f_clean["_flow_date"] = pd.to_datetime(f_clean["flow_date"], errors="coerce").dt.date
            flows_by_key = {
                key: grp.sort_values("slot_start_min")
                for key, grp in f_clean.groupby(["meter_id", "_flow_date"])
            }

            lat_vals = pd.to_numeric(df.get("latitude"), errors="coerce")
            lon_vals = pd.to_numeric(df.get("longitude"), errors="coerce")
            valid_geo_mask = lat_vals.notna() & lon_vals.notna()

            for idx in df.index[valid_geo_mask]:
                ilat, ilon = float(lat_vals.loc[idx]), float(lon_vals.loc[idx])
                _, meter_pos = meter_tree.query([ilat, ilon], k=1)
                meter_row = valid_meters.iloc[int(meter_pos)]
                dist_km = haversine_km(
                    ilat, ilon, float(meter_row["latitude"]), float(meter_row["longitude"])
                )
                if dist_km > max_sensor_km:
                    continue

                df.at[idx, "nearest_meter_dist_km"] = round(dist_km, 3)
                key = (str(meter_row["meter_id"]), df.at[idx, "_obs_date"])
                grp = flows_by_key.get(key)
                if grp is None or grp.empty:
                    continue

                obs_min = int(df.at[idx, "_obs_min"])
                # Strictly prior or same-minute reading within 45 minutes (zero future leakage)
                prior = grp[
                    (grp["slot_start_min"] <= obs_min) & (grp["slot_start_min"] >= obs_min - 45)
                ]
                if not prior.empty:
                    latest = prior.iloc[-1]
                    df.at[idx, "flow_vehicles_15m"] = latest.get("total_vehicles")
                    df.at[idx, "flow_speed_avg"] = latest.get("speed_avg")

    # 3. Spatial-temporal Camera CV join (strictly captured_at <= start_date within 60 min)
    cv_cols = [
        "cam_brightness_mean",
        "cam_contrast_std",
        "cam_edge_density",
        "cam_fog_visibility_score",
        "cam_road_clutter_score",
    ]
    for col in cv_cols:
        if col not in df.columns:
            df[col] = np.nan

    if cameras_df is not None and not cameras_df.empty and cv_df is not None and not cv_df.empty:
        valid_cams = cameras_df.dropna(subset=["latitude", "longitude"]).reset_index(drop=True)
        if not valid_cams.empty:
            cam_tree = cKDTree(valid_cams[["latitude", "longitude"]].to_numpy())
            cv_clean = cv_df.copy()
            cv_clean["_cap_ts"] = pd.to_datetime(cv_clean["captured_at"], errors="coerce", utc=True)
            cv_by_cam = {
                str(cid): grp.sort_values("_cap_ts") for cid, grp in cv_clean.groupby("camera_id")
            }

            lat_vals = pd.to_numeric(df.get("latitude"), errors="coerce")
            lon_vals = pd.to_numeric(df.get("longitude"), errors="coerce")
            valid_geo_mask = lat_vals.notna() & lon_vals.notna() & df["_ts_utc"].notna()

            for idx in df.index[valid_geo_mask]:
                ilat, ilon = float(lat_vals.loc[idx]), float(lon_vals.loc[idx])
                _, cam_pos = cam_tree.query([ilat, ilon], k=1)
                cam_row = valid_cams.iloc[int(cam_pos)]
                dist_km = haversine_km(
                    ilat, ilon, float(cam_row["latitude"]), float(cam_row["longitude"])
                )
                if dist_km > max_sensor_km:
                    continue

                grp = cv_by_cam.get(str(cam_row["camera_id"]))
                if grp is None or grp.empty:
                    continue

                inc_ts = df.at[idx, "_ts_utc"]
                min_ts = inc_ts - pd.Timedelta(minutes=60)
                prior = grp[(grp["_cap_ts"] <= inc_ts) & (grp["_cap_ts"] >= min_ts)]
                if not prior.empty:
                    latest = prior.iloc[-1]
                    for col in cv_cols:
                        df.at[idx, col] = latest.get(col)

    return df.drop(columns=["_norm_province", "_obs_date", "_obs_hour", "_obs_min", "_ts_utc"])


class EnrichmentLoader:
    """Manages ingestion and online/offline lookup of v2 multimodal Feature Store tables."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._engine: Engine | None = None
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

    def ensure_v2_tables(self) -> None:
        """Create v2 multimodal tables idempotently (safe on existing Postgres volumes)."""
        with self.engine.begin() as conn:
            for ddl in V2_DDL_STATEMENTS:
                conn.execute(text(ddl))

    def _ensure_bucket(self, bucket: str) -> None:
        try:
            self.s3_client.head_bucket(Bucket=bucket)
        except ClientError:
            self.s3_client.create_bucket(Bucket=bucket)

    def _read_sql_df(self, sql: str, params: dict[str, Any] | None = None) -> pd.DataFrame:
        with self.engine.connect() as conn:
            res = conn.execute(text(sql), params or {})
            rows = res.mappings().all()
            if not rows:
                return pd.DataFrame(columns=list(res.keys()))
            return pd.DataFrame([dict(r) for r in rows])

    def sync_meters(self, max_pages: int = 40) -> int:
        self.ensure_v2_tables()
        features = EuskadiTrafficClient().fetch_meters(max_pages=max_pages)
        dedup: dict[str, dict[str, Any]] = {}
        for feat in features:
            row = normalize_meter_feature(feat)
            if row:
                dedup[row["meter_id"]] = row
        rows = list(dedup.values())
        if not rows:
            return 0
        sql = text(
            """
            INSERT INTO dw.traffic_meters (
                meter_id, source_id, meter_code, description,
                province, municipality, latitude, longitude, updated_at
            ) VALUES (
                :meter_id, :source_id, :meter_code, :description,
                :province, :municipality, :latitude, :longitude, NOW()
            )
            ON CONFLICT (meter_id) DO UPDATE SET
                description = EXCLUDED.description,
                province = EXCLUDED.province,
                latitude = EXCLUDED.latitude,
                longitude = EXCLUDED.longitude,
                updated_at = NOW()
            """
        )
        with self.engine.begin() as conn:
            conn.execute(sql, rows)
        logger.info("Synced %s traffic meters into dw.traffic_meters", len(rows))
        return len(rows)

    def sync_cameras(self, max_pages: int = 30) -> int:
        self.ensure_v2_tables()
        raw_cams = EuskadiTrafficClient().fetch_cameras(max_pages=max_pages)
        dedup: dict[str, dict[str, Any]] = {}
        for raw in raw_cams:
            row = normalize_camera_record(raw)
            if row["camera_id"]:
                dedup[row["camera_id"]] = row
        rows = list(dedup.values())
        if not rows:
            return 0
        sql = text(
            """
            INSERT INTO dw.traffic_cameras (
                camera_id, source_id, camera_name, road, kilometer,
                address, province, url_image, latitude, longitude, updated_at
            ) VALUES (
                :camera_id, :source_id, :camera_name, :road, :kilometer,
                :address, :province, :url_image, :latitude, :longitude, NOW()
            )
            ON CONFLICT (camera_id) DO UPDATE SET
                camera_name = EXCLUDED.camera_name,
                road = EXCLUDED.road,
                kilometer = EXCLUDED.kilometer,
                url_image = EXCLUDED.url_image,
                latitude = EXCLUDED.latitude,
                longitude = EXCLUDED.longitude,
                updated_at = NOW()
            """
        )
        with self.engine.begin() as conn:
            conn.execute(sql, rows)
        logger.info("Synced %s cameras into dw.traffic_cameras", len(rows))
        return len(rows)

    def ingest_weather_range(self, start_date: date, end_date: date) -> int:
        self.ensure_v2_tables()
        rows = OpenMeteoClient(self.settings).fetch_all_provinces(start_date, end_date)
        if not rows:
            return 0
        sql = text(
            """
            INSERT INTO dw.weather_observations (
                province, obs_date, hour, temp_c, precip_mm,
                precip_3h_mm, wind_gust_kmh, weather_code, source, ingested_at
            ) VALUES (
                :province, :obs_date, :hour, :temp_c, :precip_mm,
                :precip_3h_mm, :wind_gust_kmh, :weather_code, :source, NOW()
            )
            ON CONFLICT (province, obs_date, hour) DO UPDATE SET
                temp_c = EXCLUDED.temp_c,
                precip_mm = EXCLUDED.precip_mm,
                precip_3h_mm = EXCLUDED.precip_3h_mm,
                wind_gust_kmh = EXCLUDED.wind_gust_kmh,
                weather_code = EXCLUDED.weather_code,
                ingested_at = NOW()
            """
        )
        with self.engine.begin() as conn:
            conn.execute(sql, rows)
        logger.info("Upserted %s weather observations into dw.weather_observations", len(rows))
        return len(rows)

    def ingest_flows_for_date(
        self,
        target_date: date,
        max_pages: int = 10,
        meter_ids: list[str] | None = None,
    ) -> int:
        self.ensure_v2_tables()
        client = EuskadiTrafficClient()
        raw_flows: list[dict[str, Any]] = []
        if meter_ids:
            for mid in meter_ids:
                raw_id = mid.split("_", 1)[-1]
                raw_flows.extend(
                    client.fetch_flows_by_meter(target_date, raw_id, max_pages=max_pages)
                )
        else:
            raw_flows = client.fetch_flows_by_date(target_date, max_pages=max_pages)

        dedup: dict[tuple[str, str, str], dict[str, Any]] = {}
        for raw in raw_flows:
            row = normalize_flow_record(raw)
            if row:
                dedup[(row["meter_id"], row["flow_date"], row["time_rank"])] = row
        rows = list(dedup.values())
        if not rows:
            return 0
        sql = text(
            """
            INSERT INTO dw.traffic_flows (
                meter_id, source_id, flow_date, time_rank,
                slot_start_min, total_vehicles, speed_avg, ingested_at
            ) VALUES (
                :meter_id, :source_id, :flow_date, :time_rank,
                :slot_start_min, :total_vehicles, :speed_avg, NOW()
            )
            ON CONFLICT (meter_id, flow_date, time_rank) DO UPDATE SET
                total_vehicles = EXCLUDED.total_vehicles,
                speed_avg = EXCLUDED.speed_avg,
                ingested_at = NOW()
            """
        )
        with self.engine.begin() as conn:
            conn.execute(sql, rows)
        logger.info("Upserted %s flow readings for %s", len(rows), target_date.isoformat())
        return len(rows)

    def capture_and_analyze_cameras(
        self,
        limit: int = 20,
        save_to_minio: bool = True,
    ) -> int:
        self.ensure_v2_tables()
        cams = self._read_sql_df(
            """
            SELECT camera_id, url_image
            FROM dw.traffic_cameras
            WHERE url_image IS NOT NULL AND url_image LIKE :url_prefix
              AND latitude IS NOT NULL AND longitude IS NOT NULL
            ORDER BY CASE source_id WHEN '2' THEN 0 WHEN '6' THEN 1 ELSE 2 END, camera_id
            """,
            {"url_prefix": "http%"},
        )
        if cams.empty:
            return 0

        if save_to_minio:
            self._ensure_bucket(self.settings.minio_bucket_cameras)

        now_ts = datetime.now(UTC)
        inserted_rows: list[dict[str, Any]] = []
        for _, cam in cams.iterrows():
            if len(inserted_rows) >= int(limit):
                break
            cam_id = str(cam["camera_id"])
            url = str(cam["url_image"])
            try:
                resp = requests.get(url, timeout=8)
                resp.raise_for_status()
                content_type = str(resp.headers.get("Content-Type") or "").lower()
                if "image/" not in content_type:
                    continue
                feats = extract_camera_cv_features(resp.content)
                s3_uri: str | None = None
                if save_to_minio:
                    key = f"cam_{cam_id}/{now_ts.strftime('%Y%m%d_%H%M%S')}.jpg"
                    self.s3_client.put_object(
                        Bucket=self.settings.minio_bucket_cameras,
                        Key=key,
                        Body=resp.content,
                        ContentType="image/jpeg",
                    )
                    s3_uri = f"s3://{self.settings.minio_bucket_cameras}/{key}"

                inserted_rows.append(
                    {
                        "camera_id": cam_id,
                        "captured_at": now_ts,
                        "cam_brightness_mean": feats["cam_brightness_mean"],
                        "cam_contrast_std": feats["cam_contrast_std"],
                        "cam_edge_density": feats["cam_edge_density"],
                        "cam_fog_visibility_score": feats["cam_fog_visibility_score"],
                        "cam_road_clutter_score": feats["cam_road_clutter_score"],
                        "cam_vehicle_count": feats.get("cam_vehicle_count"),
                        "cam_heavy_vehicle_count": feats.get("cam_heavy_vehicle_count"),
                        "image_width": feats["image_width"],
                        "image_height": feats["image_height"],
                        "snapshot_s3_uri": s3_uri,
                    }
                )
            except Exception as exc:
                logger.debug("Skipping camera %s (%s): %s", cam_id, url, exc)

        if not inserted_rows:
            return 0

        sql = text(
            """
            INSERT INTO dw.camera_cv_features (
                camera_id, captured_at, cam_brightness_mean, cam_contrast_std,
                cam_edge_density, cam_fog_visibility_score, cam_road_clutter_score,
                cam_vehicle_count, cam_heavy_vehicle_count,
                image_width, image_height, snapshot_s3_uri
            ) VALUES (
                :camera_id, :captured_at, :cam_brightness_mean, :cam_contrast_std,
                :cam_edge_density, :cam_fog_visibility_score, :cam_road_clutter_score,
                :cam_vehicle_count, :cam_heavy_vehicle_count,
                :image_width, :image_height, :snapshot_s3_uri
            )
            """
        )
        with self.engine.begin() as conn:
            conn.execute(sql, inserted_rows)
        logger.info("Captured & analyzed %s camera snapshots", len(inserted_rows))
        return len(inserted_rows)

    def load_cameras_dataframe(self) -> pd.DataFrame:
        self.ensure_v2_tables()
        return self._read_sql_df(
            """
            SELECT camera_id, source_id, camera_name, road, kilometer,
                   address, province, url_image, latitude, longitude
            FROM dw.traffic_cameras
            WHERE latitude IS NOT NULL AND longitude IS NOT NULL
            """
        )

    def load_enriched_labeled_dataframe(
        self,
        lookback_days: int | None = 45,
        exclude_routine_passes: bool = True,
    ) -> pd.DataFrame:
        """Load labeled incidences enriched with weather, flows, and camera CV features."""
        self.ensure_v2_tables()

        conditions = ["severity_label IS NOT NULL"]
        params: dict[str, Any] = {}
        if exclude_routine_passes:
            conditions.append(
                "incidence_type NOT IN ('Puertos de montaña', 'Vialidad invernal tramos')"
            )
        if lookback_days is not None:
            conditions.append("raw_date >= CURRENT_DATE - :lookback_days")
            params["lookback_days"] = int(lookback_days)

        where_clause = "WHERE " + " AND ".join(conditions)
        incidences = self._read_sql_df(
            f"""
            SELECT incidence_id, incidence_type, province, cause, city_town,
                   start_date, pk_start, pk_end, direction, road,
                   latitude, longitude, incidence_level, severity_label, raw_date
            FROM dw.traffic_incidences
            {where_clause}
            ORDER BY COALESCE(start_date, raw_date::timestamp with time zone) ASC
            """,
            params,
        )
        if incidences.empty:
            return incidences

        weather_filter = (
            "WHERE obs_date >= CURRENT_DATE - :lookback_days" if lookback_days is not None else ""
        )
        flow_filter = (
            "WHERE flow_date >= CURRENT_DATE - :lookback_days" if lookback_days is not None else ""
        )

        weather_df = self._read_sql_df(
            f"SELECT province, obs_date, hour, temp_c, precip_mm, precip_3h_mm, "
            f"wind_gust_kmh, weather_code FROM dw.weather_observations {weather_filter}",
            params,
        )
        meters_df = self._read_sql_df("SELECT meter_id, latitude, longitude FROM dw.traffic_meters")
        flows_df = self._read_sql_df(
            f"SELECT meter_id, flow_date, slot_start_min, total_vehicles, speed_avg "
            f"FROM dw.traffic_flows {flow_filter}",
            params,
        )
        cameras_df = self._read_sql_df(
            "SELECT camera_id, latitude, longitude FROM dw.traffic_cameras"
        )
        cv_df = self._read_sql_df(
            """
            SELECT camera_id, captured_at, cam_brightness_mean, cam_contrast_std,
                   cam_edge_density, cam_fog_visibility_score, cam_road_clutter_score
            FROM dw.camera_cv_features
            WHERE captured_at >= NOW() - INTERVAL '90 days'
            """
        )

        return enrich_incidences_dataframe(
            incidences_df=incidences,
            weather_df=weather_df,
            meters_df=meters_df,
            flows_df=flows_df,
            cameras_df=cameras_df,
            cv_df=cv_df,
        )

    def lookup_online_enrichment(
        self,
        province: str,
        lat: float | None,
        lon: float | None,
        hour: int,
    ) -> dict[str, Any]:
        """Fast (<5 ms) online Feature Store lookup for FastAPI serving."""
        enriched: dict[str, Any] = {}
        norm_prov = normalize_province(province)
        today = date.today()
        yesterday = today - timedelta(days=1)

        weather = self._read_sql_df(
            """
            SELECT temp_c, precip_mm, precip_3h_mm, wind_gust_kmh
            FROM dw.weather_observations
            WHERE province = :province AND obs_date >= :min_date AND hour = :hour
            ORDER BY obs_date DESC
            LIMIT 1
            """,
            {"province": norm_prov, "min_date": yesterday, "hour": int(hour)},
        )
        if not weather.empty:
            row = weather.iloc[0]
            for k in ("temp_c", "precip_mm", "precip_3h_mm", "wind_gust_kmh"):
                if pd.notna(row[k]):
                    enriched[k] = float(row[k])

        if lat is not None and lon is not None and not np.isnan(lat) and not np.isnan(lon):
            meters = self._read_sql_df(
                "SELECT meter_id, latitude, longitude FROM dw.traffic_meters"
            )
            if not meters.empty:
                best_meter = None
                best_dist = float("inf")
                for _, m in meters.iterrows():
                    d = haversine_km(lat, lon, float(m["latitude"]), float(m["longitude"]))
                    if d < best_dist:
                        best_dist = d
                        best_meter = str(m["meter_id"])
                if best_meter and best_dist <= 5.0:
                    enriched["nearest_meter_dist_km"] = round(best_dist, 3)
                    flow = self._read_sql_df(
                        """
                        SELECT total_vehicles, speed_avg
                        FROM dw.traffic_flows
                        WHERE meter_id = :meter_id AND flow_date >= :min_date
                        ORDER BY flow_date DESC, slot_start_min DESC
                        LIMIT 1
                        """,
                        {"meter_id": best_meter, "min_date": yesterday},
                    )
                    if not flow.empty:
                        if pd.notna(flow.iloc[0]["total_vehicles"]):
                            enriched["flow_vehicles_15m"] = float(flow.iloc[0]["total_vehicles"])
                        if pd.notna(flow.iloc[0]["speed_avg"]):
                            enriched["flow_speed_avg"] = float(flow.iloc[0]["speed_avg"])

        return enriched

    def backfill_active_flows(
        self,
        days: int = 21,
        end_date: date | None = None,
        meter_ids: list[str] | tuple[str, ...] | None = None,
        workers: int = 6,
        skip_existing: bool = True,
    ) -> int:
        """Parallel backfill of hourly/15-min flow+speed readings for active speed meters."""
        self.ensure_v2_tables()
        target_end = end_date or date.today()
        target_meters = list(meter_ids or ACTIVE_SPEED_METER_IDS)
        dates = [target_end - timedelta(days=offset) for offset in range(max(days, 1))]

        existing_pairs: set[tuple[str, date]] = set()
        if skip_existing and dates:
            existing_df = self._read_sql_df(
                """
                SELECT DISTINCT meter_id, flow_date
                FROM dw.traffic_flows
                WHERE flow_date >= :min_date AND flow_date <= :max_date
                """,
                {"min_date": min(dates), "max_date": max(dates)},
            )
            for _, row in existing_df.iterrows():
                fd = row["flow_date"]
                if isinstance(fd, datetime):
                    fd = fd.date()
                existing_pairs.add((str(row["meter_id"]), fd))

        jobs = [
            (mid, d)
            for d in dates
            for mid in target_meters
            if not (skip_existing and (mid, d) in existing_pairs)
        ]
        if not jobs:
            logger.info(
                "All %s active meter-day flow pairs already present.",
                len(dates) * len(target_meters),
            )
            return 0

        def _fetch_job(mid: str, d: date) -> list[dict[str, Any]]:
            raw_id = mid.split("_", 1)[-1]
            raw_rows = EuskadiTrafficClient().fetch_flows_by_meter(d, raw_id, max_pages=10)
            out: list[dict[str, Any]] = []
            for r in raw_rows:
                norm = normalize_flow_record(r)
                if norm and norm["meter_id"] == mid:
                    out.append(norm)
            return out

        dedup: dict[tuple[str, str, str], dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=max(1, min(workers, 10))) as pool:
            futs = [pool.submit(_fetch_job, mid, d) for mid, d in jobs]
            for fut in as_completed(futs):
                try:
                    for item in fut.result():
                        dedup[(item["meter_id"], item["flow_date"], item["time_rank"])] = item
                except Exception as exc:
                    logger.debug("Active meter flow fetch skipped: %s", exc)

        rows = list(dedup.values())
        if not rows:
            return 0

        sql = text(
            """
            INSERT INTO dw.traffic_flows (
                meter_id, source_id, flow_date, time_rank,
                slot_start_min, total_vehicles, speed_avg, ingested_at
            ) VALUES (
                :meter_id, :source_id, :flow_date, :time_rank,
                :slot_start_min, :total_vehicles, :speed_avg, NOW()
            )
            ON CONFLICT (meter_id, flow_date, time_rank) DO UPDATE SET
                total_vehicles = EXCLUDED.total_vehicles,
                speed_avg = EXCLUDED.speed_avg,
                ingested_at = NOW()
            """
        )
        with self.engine.begin() as conn:
            conn.execute(sql, rows)
        logger.info("Backfilled %s active flow+speed rows across %s jobs.", len(rows), len(jobs))
        return len(rows)

    def load_flows_training_dataframe(self, lookback_days: int = 45) -> pd.DataFrame:
        """Load speed+weather enriched flow observations ordered chronologically."""
        self.ensure_v2_tables()
        return self._read_sql_df(
            """
            SELECT f.meter_id, f.flow_date, f.time_rank, f.slot_start_min,
                   f.total_vehicles, f.speed_avg,
                   COALESCE(m.province, 'BIZKAIA') AS province,
                   COALESCE(NULLIF(m.description, ''), m.municipality, f.meter_id) AS description,
                   m.latitude, m.longitude,
                   w.temp_c, w.precip_mm, w.precip_3h_mm, w.wind_gust_kmh
            FROM dw.traffic_flows f
            LEFT JOIN dw.traffic_meters m ON f.meter_id = m.meter_id
            LEFT JOIN dw.weather_observations w
              ON w.province = COALESCE(m.province, 'BIZKAIA')
             AND w.obs_date = f.flow_date
             AND w.hour = LEAST(23, GREATEST(0, f.slot_start_min / 60))
            WHERE f.speed_avg IS NOT NULL
              AND f.speed_avg > 0
              AND f.total_vehicles IS NOT NULL
              AND f.total_vehicles > 0
              AND f.slot_start_min IS NOT NULL
              AND f.flow_date >= CURRENT_DATE - :lookback_days
            ORDER BY f.flow_date ASC, f.slot_start_min ASC, f.meter_id ASC
            """,
            {"lookback_days": int(lookback_days)},
        )

    def load_active_speed_meters(self) -> pd.DataFrame:
        """Return active sensors that have valid speed readings with free-flow reference."""
        self.ensure_v2_tables()
        return self._read_sql_df(
            """
            SELECT f.meter_id,
                   COALESCE(m.province, 'BIZKAIA') AS province,
                   COALESCE(NULLIF(m.description, ''), m.municipality, f.meter_id) AS description,
                   m.latitude, m.longitude,
                   COUNT(*) AS readings,
                   ROUND(AVG(f.speed_avg)::numeric, 1) AS avg_speed_kmh,
                   ROUND(PERCENTILE_CONT(0.90) WITHIN GROUP (ORDER BY f.speed_avg)::numeric, 1)
                       AS free_flow_speed_kmh
            FROM dw.traffic_flows f
            JOIN dw.traffic_meters m ON f.meter_id = m.meter_id
            WHERE f.speed_avg IS NOT NULL AND f.speed_avg > 0
              AND m.latitude IS NOT NULL AND m.longitude IS NOT NULL
            GROUP BY f.meter_id, m.province, m.description, m.municipality, m.latitude, m.longitude
            HAVING COUNT(*) >= 5
            ORDER BY readings DESC, f.meter_id ASC
            """
        )
