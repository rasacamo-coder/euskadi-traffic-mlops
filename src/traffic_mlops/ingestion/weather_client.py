"""Weather clients: Euskalmet RS256 JWT client and open Open-Meteo historical/live fallback."""

from __future__ import annotations

import logging
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import jwt
import pandas as pd
import requests

from traffic_mlops.config import Settings, get_settings

logger = logging.getLogger(__name__)

PROVINCE_CENTROIDS: dict[str, tuple[float, float]] = {
    "ARABA": (42.8467, -2.6716),
    "BIZKAIA": (43.2630, -2.9350),
    "GIPUZKOA": (43.3183, -1.9812),
}


class EuskalmetJWTClient:
    """Client handling RS256 JWT generation for Open Data Euskadi's Euskalmet API."""

    def __init__(
        self,
        private_key_pem: str | None = None,
        private_key_path: str | None = None,
        email: str | None = None,
        issuer: str | None = None,
        base_url: str | None = None,
    ) -> None:
        settings = get_settings()
        self.base_url = (base_url or settings.euskalmet_api_url).rstrip("/")
        self.email = email or settings.euskalmet_email or ""
        self.issuer = issuer or settings.euskalmet_issuer
        self._private_key_pem = private_key_pem
        self._private_key_path = private_key_path or settings.euskalmet_private_key_path

    @property
    def is_configured(self) -> bool:
        if self._private_key_pem:
            return True
        return bool(self._private_key_path and Path(self._private_key_path).exists())

    def _load_private_key(self) -> str:
        if self._private_key_pem:
            return self._private_key_pem
        if self._private_key_path and Path(self._private_key_path).exists():
            return Path(self._private_key_path).read_text(encoding="utf-8")
        raise RuntimeError("Euskalmet private key PEM is not configured.")

    def generate_jwt(self, ttl_seconds: int = 300) -> str:
        """Create an RS256-signed JWT matching Open Data Euskadi Euskalmet specification."""
        now = int(time.time())
        payload: dict[str, Any] = {
            "aud": "met01.apikey",
            "iss": self.issuer,
            "version": "1.0.0",
            "iat": now,
            "exp": now + ttl_seconds,
        }
        if self.email:
            payload["email"] = self.email

        token = jwt.encode(
            payload,
            self._load_private_key(),
            algorithm="RS256",
            headers={"alg": "RS256"},
        )
        return str(token)

    def get(self, resource_path: str, timeout: int = 20) -> dict[str, Any]:
        """Execute an authenticated GET request against Euskalmet REST API."""
        token = self.generate_jwt()
        url = f"{self.base_url}/{resource_path.lstrip('/')}"
        resp = requests.get(
            url,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        return resp.json()


class OpenMeteoClient:
    """Open, zero-key weather client providing hourly Basque Country weather archive + live."""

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
            # Forecast endpoint cleanly returns recent past days and current day up to today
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

    def fetch_all_provinces(
        self,
        start_date: date,
        end_date: date,
    ) -> list[dict[str, Any]]:
        """Fetch hourly weather observations for ARABA, BIZKAIA, and GIPUZKOA."""
        all_rows: list[dict[str, Any]] = []
        for province in PROVINCE_CENTROIDS:
            all_rows.extend(self.fetch_province_weather(province, start_date, end_date))
        logger.info(
            "Fetched %s hourly weather rows across %s provinces (%s -> %s)",
            len(all_rows),
            len(PROVINCE_CENTROIDS),
            start_date.isoformat(),
            end_date.isoformat(),
        )
        return all_rows
