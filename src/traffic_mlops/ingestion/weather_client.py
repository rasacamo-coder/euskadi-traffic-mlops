"""Open-Meteo hourly weather client for Basque Country provinces."""

from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Any

import pandas as pd
import requests

from traffic_mlops.config import Settings, get_settings

logger = logging.getLogger(__name__)

PROVINCE_CENTROIDS: dict[str, tuple[float, float]] = {
    "ARABA": (42.8467, -2.6716),
    "BIZKAIA": (43.2630, -2.9350),
    "GIPUZKOA": (43.3183, -1.9812),
}


class OpenMeteoClient:
    """Zero-key weather client providing hourly Basque Country weather archive and forecast."""

    def __init__(self, settings: Settings | None = None, timeout: int = 30) -> None:
        self.settings = settings or get_settings()
        self.timeout = timeout

    def _fetch_hourly_chunk(
        self,
        url: str,
        lat: float,
        lon: float,
        start_date: date,
        end_date: date,
    ) -> pd.DataFrame:
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "hourly": "temperature_2m,precipitation,wind_gusts_10m,weather_code",
            "timezone": "UTC",
        }
        resp = requests.get(url, params=params, timeout=self.timeout)
        resp.raise_for_status()
        hourly = resp.json().get("hourly") or {}
        times = hourly.get("time") or []
        if not times:
            return pd.DataFrame()

        return pd.DataFrame(
            {
                "timestamp": pd.to_datetime(times, utc=True),
                "temp_c": pd.to_numeric(hourly.get("temperature_2m"), errors="coerce"),
                "precip_mm": pd.to_numeric(hourly.get("precipitation"), errors="coerce"),
                "wind_gust_kmh": pd.to_numeric(hourly.get("wind_gusts_10m"), errors="coerce"),
                "weather_code": pd.to_numeric(hourly.get("weather_code"), errors="coerce"),
            }
        )

    def fetch_province_weather(
        self,
        province: str,
        start_date: date,
        end_date: date,
    ) -> list[dict[str, Any]]:
        """Fetch hourly weather observations for a Basque province across [start_date, end_date]."""
        lat, lon = PROVINCE_CENTROIDS[province]
        today = date.today()
        archive_cutoff = today - timedelta(days=2)

        chunks: list[pd.DataFrame] = []
        if start_date <= archive_cutoff:
            hist_end = min(end_date, archive_cutoff)
            chunks.append(
                self._fetch_hourly_chunk(
                    self.settings.open_meteo_archive_url, lat, lon, start_date, hist_end
                )
            )
        if end_date > archive_cutoff:
            recent_start = max(start_date, archive_cutoff + timedelta(days=1))
            recent_end = min(end_date, today)
            if recent_start <= recent_end:
                chunks.append(
                    self._fetch_hourly_chunk(
                        self.settings.open_meteo_forecast_url, lat, lon, recent_start, recent_end
                    )
                )

        valid_chunks = [c for c in chunks if not c.empty]
        if not valid_chunks:
            return []

        df = (
            pd.concat(valid_chunks, ignore_index=True)
            .drop_duplicates(subset=["timestamp"])
            .sort_values("timestamp")
            .reset_index(drop=True)
        )
        df["precip_mm"] = df["precip_mm"].fillna(0.0)
        df["precip_3h_mm"] = df["precip_mm"].rolling(window=3, min_periods=1).sum()

        rows: list[dict[str, Any]] = []
        for _, row in df.iterrows():
            ts = row["timestamp"]
            rows.append(
                {
                    "province": province,
                    "obs_date": ts.date(),
                    "hour": int(ts.hour),
                    "temp_c": None if pd.isna(row["temp_c"]) else round(float(row["temp_c"]), 2),
                    "precip_mm": round(float(row["precip_mm"]), 2),
                    "precip_3h_mm": round(float(row["precip_3h_mm"]), 2),
                    "wind_gust_kmh": (
                        None
                        if pd.isna(row["wind_gust_kmh"])
                        else round(float(row["wind_gust_kmh"]), 2)
                    ),
                    "weather_code": (
                        None if pd.isna(row["weather_code"]) else int(row["weather_code"])
                    ),
                    "source": "open_meteo",
                }
            )
        return rows
