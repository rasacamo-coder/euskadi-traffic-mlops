"""Client and passive collector for the Basque Government (DT-GV) DATEX II v1.0 XML feed."""

from __future__ import annotations

import json
import logging
import math
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from typing import Any

import pandas as pd
import requests
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError

from traffic_mlops.config import Settings, get_settings
from traffic_mlops.features.preprocessing import (
    clean_coordinates,
    normalize_province,
    normalize_road,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")

DETAIL_SUBTYPE_ES: dict[str, str] = {
    "rearCollision": "Alcance / Colisión trasera",
    "vehicleOffRoad": "Salida de vía",
    "headOnCollision": "Colisión frontal",
    "sideCollision": "Colisión lateral",
    "multipleVehicleCollision": "Colisión múltiple",
    "accident": "Accidente",
    "brokenDownVehicle": "Vehículo averiado",
    "brokenDownHeavyLorry": "Camión / vehículo pesado averiado",
    "objectOnTheRoad": "Obstáculo en calzada",
    "spillageOnTheRoad": "Derrame / carga en calzada",
    "shedLoad": "Carga caída",
    "animalOnTheRoad": "Animal en calzada",
    "flooding": "Balsa / inundación",
    "snowOnTheRoad": "Nieve en calzada",
    "ice": "Hielo en calzada",
    "maintenanceWorks": "Obras de conservación",
    "constructionWorks": "Obras en calzada",
    "roadMarkingWork": "Señalización / pintado",
}

LAYOUT_EFFECT_ES: dict[str, str] = {
    "laneClosures": "Cierre de carril",
    "lanesDeviated": "Carriles desviados",
    "roadLayoutUnchanged": "Trazado sin cambios",
    "carriagewayClosures": "Cierre de calzada",
    "narrowLanes": "Estrechamiento de carriles",
}

RESTRICTION_ES: dict[str, str] = {
    "lanesBlocked": "Carriles bloqueados",
    "roadPartiallyObstructed": "Calzada parcialmente obstruida",
    "roadBlocked": "Calzada cortada",
    "carriagewayBlocked": "Calzada bloqueada",
    "speedLimit": "Limitación de velocidad",
}

_UPSERT_DATEX2_SQL = text(
    """
    INSERT INTO dw.datex2_situations (
        record_id, record_version, captured_at, creation_time, version_time,
        record_type, detail_subtype, road_number, province, municipality,
        latitude, longitude, length_affected_m, lanes_restricted,
        road_layout_effect, traffic_restriction, cause_description,
        impact_on_traffic, delays_type
    ) VALUES (
        :record_id, :record_version, :captured_at, :creation_time, :version_time,
        :record_type, :detail_subtype, :road_number, :province, :municipality,
        :latitude, :longitude, :length_affected_m, :lanes_restricted,
        :road_layout_effect, :traffic_restriction, :cause_description,
        :impact_on_traffic, :delays_type
    )
    ON CONFLICT (record_id, record_version) DO UPDATE SET
        captured_at         = EXCLUDED.captured_at,
        length_affected_m   = COALESCE(
            EXCLUDED.length_affected_m, dw.datex2_situations.length_affected_m
        ),
        lanes_restricted    = COALESCE(
            EXCLUDED.lanes_restricted, dw.datex2_situations.lanes_restricted
        ),
        road_layout_effect  = COALESCE(
            EXCLUDED.road_layout_effect, dw.datex2_situations.road_layout_effect
        ),
        traffic_restriction = COALESCE(
            EXCLUDED.traffic_restriction, dw.datex2_situations.traffic_restriction
        ),
        cause_description   = COALESCE(
            EXCLUDED.cause_description, dw.datex2_situations.cause_description
        )
    """
)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    d_lat = math.radians(lat2 - lat1)
    d_lon = math.radians(lon2 - lon1)
    a = (
        math.sin(d_lat / 2) ** 2
        + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(d_lon / 2) ** 2
    )
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def _parse_ts(raw: str | None) -> datetime | None:
    if not raw:
        return None
    ts = pd.to_datetime(raw, errors="coerce", utc=True)
    return None if pd.isna(ts) else ts.to_pydatetime()


def _parse_int(raw: str | None) -> int | None:
    if not raw:
        return None
    try:
        return int(float(raw.strip()))
    except ValueError:
        return None


def _parse_float(raw: str | None) -> float | None:
    if not raw:
        return None
    try:
        return float(raw.strip())
    except ValueError:
        return None


def parse_datex2_xml(xml_bytes: bytes) -> list[dict[str, Any]]:
    """Parse DT-GV DATEX II v1.0 XML bytes into normalized situation records."""
    root = ET.fromstring(xml_bytes)
    now_utc = datetime.now(UTC)
    records: list[dict[str, Any]] = []

    for rec in root.findall(".//{*}situationRecord"):
        raw_type = rec.attrib.get("{http://www.w3.org/2001/XMLSchema-instance}type", "Situation")
        rec_type = raw_type.split(":")[-1]
        rec_id = (
            rec.findtext(".//{*}situationRecordCreationReference") or rec.attrib.get("id") or ""
        ).strip()
        if not rec_id:
            continue

        version = _parse_int(rec.findtext(".//{*}situationRecordVersion")) or 1
        raw_road = rec.findtext(".//{*}roadNumber")
        road_clean = normalize_road(raw_road) if raw_road else None
        if road_clean in {"DESCONOCIDO", "DESCONOCIDA", "OTRA"}:
            road_clean = None

        lat, lon = clean_coordinates(
            rec.findtext(".//{*}latitude"),
            rec.findtext(".//{*}longitude"),
        )
        lat_val = None if pd.isna(lat) else float(lat)
        lon_val = None if pd.isna(lon) else float(lon)

        # Infer province and municipality cleanly from descriptive TPEG tags
        province: str | None = None
        municipality: str | None = None
        for name_el in rec.findall(".//{*}tpegpointLocation//{*}name"):
            desc = (name_el.findtext(".//{*}descriptor//{*}value") or "").strip()
            ntype = (name_el.findtext(".//{*}tpegNameType") or "").strip()
            if ntype in {"county", "other"} and desc.upper() in {"BIZKAIA", "GIPUZKOA", "ARABA"}:
                province = normalize_province(desc)
            elif ntype == "townName" and desc:
                municipality = desc

        detail_subtype = (
            rec.findtext(".//{*}accidentType")
            or rec.findtext(".//{*}vehicleObstructionType")
            or rec.findtext(".//{*}obstructionType")
            or rec.findtext(".//{*}roadMaintenanceType")
        )
        cause_desc = (rec.findtext(".//{*}causeDescription//{*}value") or "").strip() or None

        records.append(
            {
                "record_id": rec_id,
                "record_version": version,
                "captured_at": now_utc,
                "creation_time": _parse_ts(rec.findtext(".//{*}situationRecordCreationTime")),
                "version_time": _parse_ts(rec.findtext(".//{*}situationRecordVersionTime")),
                "record_type": rec_type,
                "detail_subtype": detail_subtype.strip() if detail_subtype else None,
                "road_number": road_clean,
                "province": province,
                "municipality": municipality,
                "latitude": lat_val,
                "longitude": lon_val,
                "length_affected_m": _parse_float(rec.findtext(".//{*}lengthAffected")),
                "lanes_restricted": _parse_int(rec.findtext(".//{*}numberOfLanesRestricted")),
                "road_layout_effect": (rec.findtext(".//{*}effectOnRoadLayout") or "").strip()
                or None,
                "traffic_restriction": (rec.findtext(".//{*}trafficRestrictionType") or "").strip()
                or None,
                "cause_description": cause_desc,
                "impact_on_traffic": (rec.findtext(".//{*}impactOnTraffic") or "").strip() or None,
                "delays_type": (rec.findtext(".//{*}delaysType") or "").strip() or None,
            }
        )

    return records


def fetch_live_datex2_situations(url: str | None = None, timeout: int = 20) -> list[dict[str, Any]]:
    """Download and parse the active Basque Government (DT-GV) DATEX II feed."""
    target_url = url or get_settings().datex2_dtgv_url
    resp = requests.get(
        target_url,
        timeout=timeout,
        headers={"User-Agent": "EuskadiTrafficMLOps/1.0"},
    )
    resp.raise_for_status()
    return parse_datex2_xml(resp.content)


def format_datex2_summary_es(rec: dict[str, Any] | None) -> str:
    """Format physical DATEX II attributes into a concise Spanish summary."""
    if not rec:
        return ""
    parts: list[str] = []
    sub = rec.get("detail_subtype")
    if sub:
        parts.append(DETAIL_SUBTYPE_ES.get(sub, sub))
    length_m = rec.get("length_affected_m")
    if length_m is not None and float(length_m) > 0:
        km = float(length_m) / 1000.0
        parts.append(f"tramo afectado: {km:.1f} km" if km >= 1.0 else f"tramo: {int(length_m)} m")
    lanes = rec.get("lanes_restricted")
    if lanes is not None and int(lanes) > 0:
        parts.append(f"{int(lanes)} carril(es) restringido(s)")
    restr = rec.get("traffic_restriction")
    if restr:
        parts.append(RESTRICTION_ES.get(restr, restr))
    layout = rec.get("road_layout_effect")
    if layout and layout != "roadLayoutUnchanged":
        parts.append(LAYOUT_EFFECT_ES.get(layout, layout))
    ver = rec.get("record_version")
    if ver:
        parts.append(f"ficha v{int(ver)}")
    return " · ".join(parts)


def match_datex2_to_incidence(
    inc_road: str | None,
    inc_lat: float | None,
    inc_lon: float | None,
    inc_province: str | None,
    records: list[dict[str, Any]],
    max_km: float = 1.5,
) -> dict[str, Any] | None:
    """Match an Open Data Euskadi incidence to its corresponding DT-GV DATEX II record."""
    if not records or not inc_road:
        return None

    target_road = normalize_road(inc_road)
    target_prov = normalize_province(inc_province) if inc_province else None
    same_road = [r for r in records if r.get("road_number") == target_road]
    if not same_road:
        return None

    has_coords = (
        inc_lat is not None
        and inc_lon is not None
        and not pd.isna(inc_lat)
        and not pd.isna(inc_lon)
    )
    if has_coords:
        best_rec: dict[str, Any] | None = None
        best_dist = float("inf")
        for rec in same_road:
            rlat, rlon = rec.get("latitude"), rec.get("longitude")
            if rlat is None or rlon is None:
                continue
            d = _haversine_km(float(inc_lat), float(inc_lon), float(rlat), float(rlon))
            if d <= max_km and d < best_dist:
                best_dist = d
                best_rec = rec
        if best_rec is not None:
            return best_rec

    # Fallback when DT-GV record lacks GPS coordinates: unique non-works match on road+province
    non_works = [
        r
        for r in same_road
        if r.get("record_type") not in {"MaintenanceWorks", "ConstructionWorks", "Activities"}
        and (not target_prov or not r.get("province") or r.get("province") == target_prov)
    ]
    if len(non_works) == 1:
        return non_works[0]
    return None


class Datex2CollectorService:
    """Passive collector persisting DT-GV DATEX II situation snapshots for future research."""

    def __init__(self, settings: Settings | None = None, engine: Engine | None = None) -> None:
        self.settings = settings or get_settings()
        self._engine: Engine | None = engine
        self._owns_engine: bool = engine is None

    @property
    def engine(self) -> Engine:
        if self._engine is None:
            self._engine = create_engine(self.settings.dw_sqlalchemy_url, pool_pre_ping=True)
        return self._engine

    def ensure_datex2_table(self) -> None:
        if inspect(self.engine).has_table("datex2_situations", schema="dw"):
            return
        ddl = """
        CREATE TABLE IF NOT EXISTS dw.datex2_situations (
            record_id             TEXT NOT NULL,
            record_version        INTEGER NOT NULL,
            captured_at           TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
            creation_time         TIMESTAMP,
            version_time          TIMESTAMP,
            record_type           TEXT NOT NULL,
            detail_subtype        TEXT,
            road_number           TEXT,
            province              TEXT,
            municipality          TEXT,
            latitude              DOUBLE PRECISION,
            longitude             DOUBLE PRECISION,
            length_affected_m     DOUBLE PRECISION,
            lanes_restricted      INTEGER,
            road_layout_effect    TEXT,
            traffic_restriction   TEXT,
            cause_description     TEXT,
            impact_on_traffic     TEXT,
            delays_type           TEXT,
            PRIMARY KEY (record_id, record_version)
        )
        """
        if self.engine.dialect.name == "sqlite":
            idx_1 = (
                "CREATE INDEX IF NOT EXISTS dw.idx_datex2_situations_road "
                "ON datex2_situations (road_number)"
            )
            idx_2 = (
                "CREATE INDEX IF NOT EXISTS dw.idx_datex2_situations_captured "
                "ON datex2_situations (captured_at)"
            )
        else:
            idx_1 = (
                "CREATE INDEX IF NOT EXISTS idx_datex2_situations_road "
                "ON dw.datex2_situations (road_number)"
            )
            idx_2 = (
                "CREATE INDEX IF NOT EXISTS idx_datex2_situations_captured "
                "ON dw.datex2_situations (captured_at)"
            )
        try:
            with self.engine.begin() as conn:
                conn.execute(text(ddl))
                conn.execute(text(idx_1))
                conn.execute(text(idx_2))
        except IntegrityError:
            if not inspect(self.engine).has_table("datex2_situations", schema="dw"):
                raise

    def collect_snapshot(self, url: str | None = None) -> dict[str, Any]:
        """Fetch live DT-GV DATEX II XML and upsert all situation versions."""
        try:
            self.ensure_datex2_table()
            records = fetch_live_datex2_situations(url=url or self.settings.datex2_dtgv_url)
            if records:
                with self.engine.begin() as conn:
                    conn.execute(_UPSERT_DATEX2_SQL, records)
            summary = {
                "fetched_records": len(records),
                "accidents": sum(1 for r in records if r["record_type"] == "Accident"),
                "with_length_affected": sum(
                    1 for r in records if r.get("length_affected_m") is not None
                ),
            }
            logger.info("DT-GV DATEX II snapshot stored: %s", summary)
            return summary
        finally:
            if self._owns_engine and self._engine is not None:
                self._engine.dispose()
                self._engine = None


def main() -> None:
    print(json.dumps(Datex2CollectorService().collect_snapshot(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
