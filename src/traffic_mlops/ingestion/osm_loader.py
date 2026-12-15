"""Offline OpenStreetMap road geometry ingestion and fast cKDTree spatial lookup."""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy.spatial import cKDTree
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError

from traffic_mlops.config import Settings, get_settings
from traffic_mlops.features.preprocessing import clean_coordinates, normalize_road

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")

DRIVABLE_HIGHWAYS: frozenset[str] = frozenset(
    {
        "motorway",
        "motorway_link",
        "trunk",
        "trunk_link",
        "primary",
        "primary_link",
        "secondary",
        "secondary_link",
        "tertiary",
        "tertiary_link",
        "unclassified",
        "residential",
    }
)

HIGHWAY_LABELS_ES: dict[str, str] = {
    "motorway": "Autopista / Autovía",
    "motorway_link": "Enlace / Ramal de autopista",
    "trunk": "Vía rápida / Nacional desdoblada",
    "trunk_link": "Enlace de vía rápida",
    "primary": "Carretera nacional / principal",
    "primary_link": "Enlace de carretera principal",
    "secondary": "Carretera comarcal",
    "secondary_link": "Enlace comarcal",
    "tertiary": "Carretera local",
    "tertiary_link": "Enlace local",
    "unclassified": "Vía secundaria",
    "residential": "Vía urbana",
}

_SPAIN_DEFAULT_SPEEDS: dict[str, int] = {
    "ES:motorway": 120,
    "ES:trunk": 100,
    "ES:rural": 90,
    "ES:urban": 50,
    "ES:zone30": 30,
}

_COS_EUSKADI = math.cos(math.radians(43.0))
_METERS_PER_DEG_LAT = 111_320.0
_METERS_PER_DEG_LON = 111_320.0 * _COS_EUSKADI

_UPSERT_OSM_SQL = text(
    """
    INSERT INTO dw.osm_road_segments (
        segment_id, way_id, road_ref, road_name, highway_type,
        lanes, maxspeed_kmh, is_tunnel, is_bridge, is_oneway, is_link,
        lat, lon, updated_at
    ) VALUES (
        :segment_id, :way_id, :road_ref, :road_name, :highway_type,
        :lanes, :maxspeed_kmh, :is_tunnel, :is_bridge, :is_oneway, :is_link,
        :lat, :lon, :updated_at
    )
    ON CONFLICT (segment_id) DO UPDATE SET
        way_id       = EXCLUDED.way_id,
        road_ref     = EXCLUDED.road_ref,
        road_name    = EXCLUDED.road_name,
        highway_type = EXCLUDED.highway_type,
        lanes        = EXCLUDED.lanes,
        maxspeed_kmh = EXCLUDED.maxspeed_kmh,
        is_tunnel    = EXCLUDED.is_tunnel,
        is_bridge    = EXCLUDED.is_bridge,
        is_oneway    = EXCLUDED.is_oneway,
        is_link      = EXCLUDED.is_link,
        lat          = EXCLUDED.lat,
        lon          = EXCLUDED.lon,
        updated_at   = EXCLUDED.updated_at
    """
)


def parse_osm_lanes(raw: Any) -> int | None:
    """Extract numeric lane count from OSM `lanes` tags (e.g. '2', '3;2')."""
    if raw is None:
        return None
    match = re.search(r"\d+", str(raw))
    if not match:
        return None
    val = int(match.group(0))
    return val if 1 <= val <= 12 else None


def parse_osm_maxspeed(raw: Any) -> int | None:
    """Extract speed limit in km/h from OSM `maxspeed` strings or Spanish presets."""
    if raw is None:
        return None
    txt = str(raw).strip()
    if txt in _SPAIN_DEFAULT_SPEEDS:
        return _SPAIN_DEFAULT_SPEEDS[txt]
    match = re.search(r"\d+", txt)
    if not match:
        return None
    val = int(match.group(0))
    return val if 10 <= val <= 140 else None


def normalize_osm_ref(raw: Any) -> str | None:
    """Normalize primary OSM `ref` (e.g. 'A-8; E-70' -> 'A-8')."""
    if raw is None:
        return None
    first = str(raw).split(";")[0].strip()
    if not first:
        return None
    norm = normalize_road(first)
    return None if norm in {"DESCONOCIDO", "DESCONOCIDA", "OTRA"} else norm


def format_osm_summary_es(info: dict[str, Any] | None) -> str:
    """Format matched OSM road attributes into a concise Spanish line."""
    if not info:
        return ""
    parts: list[str] = []
    hw = str(info.get("osm_highway") or "").strip()
    if hw and hw != "DESCONOCIDO":
        parts.append(HIGHWAY_LABELS_ES.get(hw, hw))
    lanes = info.get("osm_lanes")
    if lanes is not None and not (isinstance(lanes, float) and np.isnan(lanes)):
        parts.append(f"{int(lanes)} carril(es)")
    spd = info.get("osm_maxspeed")
    if spd is not None and not (isinstance(spd, float) and np.isnan(spd)):
        parts.append(f"máx. {int(spd)} km/h")
    tags: list[str] = []
    if info.get("osm_is_tunnel"):
        tags.append("túnel")
    if info.get("osm_is_bridge"):
        tags.append("puente")
    if info.get("osm_is_link") and "Enlace" not in (parts[0] if parts else ""):
        tags.append("ramal/enlace")
    if tags:
        parts.append(", ".join(tags))
    return " · ".join(parts)


class OSMRoadIndex:
    """In-memory cKDTree index over Basque Country OSM drivable road segments."""

    def __init__(self, df: pd.DataFrame) -> None:
        if df.empty:
            self._rows: list[dict[str, Any]] = []
            self._tree: cKDTree | None = None
            return

        clean_df = df.dropna(subset=["lat", "lon"]).reset_index(drop=True)
        self._rows = clean_df.to_dict(orient="records")
        coords = np.column_stack(
            [
                clean_df["lat"].to_numpy(dtype=float) * _METERS_PER_DEG_LAT,
                clean_df["lon"].to_numpy(dtype=float) * _METERS_PER_DEG_LON,
            ]
        )
        self._tree = cKDTree(coords) if len(coords) > 0 else None

    @property
    def size(self) -> int:
        return len(self._rows)

    @classmethod
    def from_engine(cls, engine: Engine) -> OSMRoadIndex | None:
        """Load cached OSM road geometry from dw.osm_road_segments if populated."""
        try:
            if not inspect(engine).has_table("osm_road_segments", schema="dw"):
                return None
            query = text(
                """
                SELECT road_ref, road_name, highway_type, lanes, maxspeed_kmh,
                       is_tunnel, is_bridge, is_link, lat, lon
                FROM dw.osm_road_segments
                """
            )
            with engine.connect() as conn:
                res = conn.execute(query)
                rows = res.fetchall()
                cols = list(res.keys())
            if not rows:
                return None
            return cls(pd.DataFrame(rows, columns=cols))
        except Exception as exc:
            logger.debug("Skipping OSMRoadIndex load: %s", exc)
            return None

    def lookup(
        self,
        lat: Any,
        lon: Any,
        road_clean: str | None = None,
        max_dist_m: float = 350.0,
    ) -> dict[str, Any]:
        """Find nearest OSM road segment, preferring exact road_ref match within radius."""
        if self._tree is None or not self._rows:
            return {}
        clat, clon = clean_coordinates(lat, lon)
        if np.isnan(clat) or np.isnan(clon):
            return {}

        k = min(8, len(self._rows))
        dists, idxs = self._tree.query(
            [clat * _METERS_PER_DEG_LAT, clon * _METERS_PER_DEG_LON],
            k=k,
        )
        if k == 1:
            dists = [float(dists)]
            idxs = [int(idxs)]

        candidates: list[tuple[float, dict[str, Any]]] = []
        for dist_m, idx in zip(dists, idxs, strict=False):
            if np.isfinite(dist_m) and float(dist_m) <= max_dist_m:
                candidates.append((float(dist_m), self._rows[int(idx)]))

        if not candidates:
            return {}

        target_ref = normalize_osm_ref(road_clean)
        chosen_dist, chosen = candidates[0]
        if target_ref:
            for dist_m, cand in candidates:
                cand_ref = normalize_osm_ref(cand.get("road_ref"))
                if cand_ref == target_ref:
                    chosen_dist, chosen = dist_m, cand
                    break

        lanes_val = chosen.get("lanes")
        spd_val = chosen.get("maxspeed_kmh")
        return {
            "osm_highway": str(chosen.get("highway_type") or "DESCONOCIDO"),
            "osm_lanes": float(lanes_val)
            if lanes_val is not None and pd.notna(lanes_val)
            else np.nan,
            "osm_maxspeed": float(spd_val) if spd_val is not None and pd.notna(spd_val) else np.nan,
            "osm_is_tunnel": 1.0 if chosen.get("is_tunnel") else 0.0,
            "osm_is_bridge": 1.0 if chosen.get("is_bridge") else 0.0,
            "osm_is_link": 1.0 if chosen.get("is_link") else 0.0,
            "osm_road_name": chosen.get("road_name"),
            "osm_distance_m": round(chosen_dist, 1),
        }

    def enrich_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Append OSM structural road attributes to any DataFrame with latitude/longitude."""
        if df.empty or self._tree is None:
            return df

        out = df.copy()
        hw_vals: list[str | None] = []
        lane_vals: list[float] = []
        spd_vals: list[float] = []
        tun_vals: list[float] = []
        brg_vals: list[float] = []
        lnk_vals: list[float] = []

        roads = out["road"] if "road" in out.columns else out.get("road_clean")
        road_iter = roads if roads is not None else [None] * len(out)

        for lat, lon, road in zip(
            out.get("latitude", [None] * len(out)),
            out.get("longitude", [None] * len(out)),
            road_iter,
            strict=False,
        ):
            match = self.lookup(lat, lon, road_clean=None if road is None else str(road))
            if match:
                hw_vals.append(match["osm_highway"])
                lane_vals.append(match["osm_lanes"])
                spd_vals.append(match["osm_maxspeed"])
                tun_vals.append(match["osm_is_tunnel"])
                brg_vals.append(match["osm_is_bridge"])
                lnk_vals.append(match["osm_is_link"])
            else:
                hw_vals.append(None)
                lane_vals.append(np.nan)
                spd_vals.append(np.nan)
                tun_vals.append(np.nan)
                brg_vals.append(np.nan)
                lnk_vals.append(np.nan)

        out["osm_highway"] = hw_vals
        out["osm_lanes"] = lane_vals
        out["osm_maxspeed"] = spd_vals
        out["osm_is_tunnel"] = tun_vals
        out["osm_is_bridge"] = brg_vals
        out["osm_is_link"] = lnk_vals
        return out


class OSMRoadContextService:
    """Downloads Geofabrik Basque Country PBF and persists road geometry to PostgreSQL."""

    def __init__(self, settings: Settings | None = None, engine: Engine | None = None) -> None:
        self.settings = settings or get_settings()
        self._engine: Engine | None = engine
        self._owns_engine: bool = engine is None

    @property
    def engine(self) -> Engine:
        if self._engine is None:
            self._engine = create_engine(self.settings.dw_sqlalchemy_url, pool_pre_ping=True)
        return self._engine

    def ensure_osm_table(self) -> None:
        """Create dw.osm_road_segments idempotently (concurrency-safe)."""
        if inspect(self.engine).has_table("osm_road_segments", schema="dw"):
            return
        ddl = """
        CREATE TABLE IF NOT EXISTS dw.osm_road_segments (
            segment_id      TEXT PRIMARY KEY,
            way_id          BIGINT NOT NULL,
            road_ref        TEXT,
            road_name       TEXT,
            highway_type    TEXT NOT NULL,
            lanes           INTEGER,
            maxspeed_kmh    INTEGER,
            is_tunnel       BOOLEAN NOT NULL DEFAULT FALSE,
            is_bridge       BOOLEAN NOT NULL DEFAULT FALSE,
            is_oneway       BOOLEAN NOT NULL DEFAULT FALSE,
            is_link         BOOLEAN NOT NULL DEFAULT FALSE,
            lat             DOUBLE PRECISION NOT NULL,
            lon             DOUBLE PRECISION NOT NULL,
            updated_at      TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """
        if self.engine.dialect.name == "sqlite":
            idx_1 = (
                "CREATE INDEX IF NOT EXISTS dw.idx_osm_road_segments_ref "
                "ON osm_road_segments (road_ref)"
            )
            idx_2 = (
                "CREATE INDEX IF NOT EXISTS dw.idx_osm_road_segments_coords "
                "ON osm_road_segments (lat, lon)"
            )
        else:
            idx_1 = (
                "CREATE INDEX IF NOT EXISTS idx_osm_road_segments_ref "
                "ON dw.osm_road_segments (road_ref)"
            )
            idx_2 = (
                "CREATE INDEX IF NOT EXISTS idx_osm_road_segments_coords "
                "ON dw.osm_road_segments (lat, lon)"
            )
        try:
            with self.engine.begin() as conn:
                conn.execute(text(ddl))
                conn.execute(text(idx_1))
                conn.execute(text(idx_2))
        except IntegrityError:
            if not inspect(self.engine).has_table("osm_road_segments", schema="dw"):
                raise

    def _download_pbf(self, target_path: Path, url: str) -> None:
        logger.info("Downloading OSM PBF from %s", url)
        with requests.get(
            url,
            stream=True,
            timeout=120,
            headers={"User-Agent": "EuskadiTrafficMLOps/1.0"},
        ) as resp:
            resp.raise_for_status()
            with target_path.open("wb") as handle:
                for chunk in resp.iter_content(chunk_size=1024 * 512):
                    if chunk:
                        handle.write(chunk)
        logger.info("Downloaded %.1f MB to %s", target_path.stat().st_size / 1e6, target_path)

    def ingest_pbf(
        self,
        pbf_path: Path | None = None,
        download_url: str | None = None,
        batch_size: int = 5000,
    ) -> dict[str, Any]:
        """Parse drivable OSM ways from PBF and upsert anchor segments into PostgreSQL."""
        import osmium

        class _WayHandler(osmium.SimpleHandler):
            def __init__(self, now_ts: datetime) -> None:
                super().__init__()
                self.rows: list[dict[str, Any]] = []
                self.ways_seen = 0
                self.now_ts = now_ts

            def way(self, w: Any) -> None:
                hw = w.tags.get("highway")
                if hw not in DRIVABLE_HIGHWAYS:
                    return
                coords = [
                    (float(n.location.lat), float(n.location.lon))
                    for n in w.nodes
                    if n.location.valid()
                ]
                if not coords:
                    return

                self.ways_seen += 1
                road_ref = normalize_osm_ref(w.tags.get("ref"))
                road_name = (w.tags.get("name") or "").strip()[:120] or None
                lanes = parse_osm_lanes(w.tags.get("lanes"))
                maxspeed = parse_osm_maxspeed(w.tags.get("maxspeed"))
                is_tunnel = w.tags.get("tunnel") in {
                    "yes",
                    "building_passage",
                    "avalanche_protector",
                }
                is_bridge = w.tags.get("bridge") in {"yes", "viaduct", "aqueduct"}
                is_oneway = w.tags.get("oneway") == "yes" or hw in {"motorway", "motorway_link"}
                is_link = hw.endswith("_link")

                n_pts = len(coords)
                if n_pts <= 2:
                    sample_indices = list(range(n_pts))
                else:
                    step = max(1, n_pts // 5)
                    sample_indices = sorted(set(range(0, n_pts, step)) | {n_pts // 2, n_pts - 1})

                for i in sample_indices:
                    lat_v, lon_v = coords[i]
                    self.rows.append(
                        {
                            "segment_id": f"{w.id}_{i}",
                            "way_id": int(w.id),
                            "road_ref": road_ref,
                            "road_name": road_name,
                            "highway_type": str(hw),
                            "lanes": lanes,
                            "maxspeed_kmh": maxspeed,
                            "is_tunnel": bool(is_tunnel),
                            "is_bridge": bool(is_bridge),
                            "is_oneway": bool(is_oneway),
                            "is_link": bool(is_link),
                            "lat": round(lat_v, 6),
                            "lon": round(lon_v, 6),
                            "updated_at": self.now_ts,
                        }
                    )

        try:
            self.ensure_osm_table()
            now_ts = datetime.now(UTC)
            handler = _WayHandler(now_ts=now_ts)

            if pbf_path is not None:
                handler.apply_file(str(pbf_path), locations=True)
            else:
                url = download_url or self.settings.osm_pbf_url
                with tempfile.TemporaryDirectory() as tmpdir:
                    tmp_pbf = Path(tmpdir) / "pais-vasco-latest.osm.pbf"
                    self._download_pbf(tmp_pbf, url)
                    handler.apply_file(str(tmp_pbf), locations=True)

            total = len(handler.rows)
            for start in range(0, total, batch_size):
                chunk = handler.rows[start : start + batch_size]
                with self.engine.begin() as conn:
                    conn.execute(_UPSERT_OSM_SQL, chunk)

            summary = {
                "drivable_ways": handler.ways_seen,
                "segments_upserted": total,
            }
            logger.info("OSM road ingestion complete: %s", summary)
            return summary
        finally:
            if self._owns_engine and self._engine is not None:
                self._engine.dispose()
                self._engine = None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest Geofabrik Basque Country OSM road geometry."
    )
    parser.add_argument("--pbf-path", type=Path, default=None)
    parser.add_argument("--url", type=str, default=None)
    args = parser.parse_args()

    result = OSMRoadContextService().ingest_pbf(pbf_path=args.pbf_path, download_url=args.url)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
