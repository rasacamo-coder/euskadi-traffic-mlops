"""HTTP client for the Open Data Euskadi Traffic REST API (v1.0)."""

from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from traffic_mlops.config import get_settings

logger = logging.getLogger(__name__)


class EuskadiTrafficClient:
    """Paginated client for https://api.euskadi.eus/traffic/v1.0/incidences."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout: int = 30,
        max_retries: int = 3,
    ) -> None:
        settings = get_settings()
        self.base_url = (base_url or settings.euskadi_traffic_api_url).rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        retry = Retry(
            total=max_retries,
            backoff_factor=0.6,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET",),
        )
        adapter = HTTPAdapter(max_retries=retry)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)

    def _get_json(self, url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        resp = self.session.get(url, params=params, timeout=self.timeout)
        resp.raise_for_status()
        # Open Data Euskadi sometimes omits charset in Content-Type; force UTF-8
        resp.encoding = "utf-8"
        return resp.json()

    def fetch_incidences_by_date(
        self,
        target_date: date,
        max_pages: int | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch all paginated traffic incidences for a specific calendar date."""
        endpoint = (
            f"{self.base_url}/incidences/byDate/"
            f"{target_date.year}/{target_date.month:02d}/{target_date.day:02d}"
        )
        all_items: list[dict[str, Any]] = []
        page = 1

        while True:
            payload = self._get_json(endpoint, params={"_page": page})
            items = payload.get("incidences") or []
            total_pages = int(payload.get("totalPages") or 1)
            all_items.extend(items)

            logger.info(
                "Fetched %s incidences for %s (page %s/%s)",
                len(items),
                target_date.isoformat(),
                page,
                total_pages,
            )

            if page >= total_pages or not items:
                break
            if max_pages is not None and page >= max_pages:
                break
            page += 1

        return all_items

    def fetch_date_range(
        self,
        start_date: date,
        end_date: date,
        max_pages_per_day: int | None = None,
    ) -> dict[date, list[dict[str, Any]]]:
        """Fetch incidences day by day across an inclusive date range."""
        results: dict[date, list[dict[str, Any]]] = {}
        current = start_date
        while current <= end_date:
            results[current] = self.fetch_incidences_by_date(current, max_pages=max_pages_per_day)
            current += timedelta(days=1)
        return results

    def fetch_current_incidences(self, max_pages: int = 3) -> list[dict[str, Any]]:
        """Fetch latest active/recent incidences from the real-time endpoint."""
        endpoint = f"{self.base_url}/incidences"
        all_items: list[dict[str, Any]] = []

        for page in range(1, max_pages + 1):
            payload = self._get_json(endpoint, params={"_page": page})
            items = payload.get("incidences") or []
            total_pages = int(payload.get("totalPages") or 1)
            all_items.extend(items)
            if page >= total_pages or not items:
                break

        return all_items
