"""Airflow DAG 04: Ingest multimodal enrichment (meters, flows, weather, cameras + CPU CV)."""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta
from typing import Any

from airflow.decorators import dag, task
from airflow.models.param import Param

logger = logging.getLogger(__name__)


@dag(
    dag_id="04_ingest_multimodal_enrichment",
    description=(
        "Ingest Open Data Euskadi meters/flows, weather (Open-Meteo/Euskalmet), "
        "and CCTV camera CV features into Feature Store."
    ),
    schedule="@hourly",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["mlops", "enrichment", "weather", "flows", "cameras", "cv"],
    params={
        "weather_days": Param(
            3,
            type="integer",
            minimum=1,
            maximum=90,
            description="Number of days of hourly weather to ingest across Basque provinces.",
        ),
        "flow_pages": Param(
            10,
            type="integer",
            minimum=1,
            maximum=50,
            description="Max pages of daily traffic flows to ingest from Open Data Euskadi.",
        ),
        "camera_sample_limit": Param(
            20,
            type="integer",
            minimum=1,
            maximum=100,
            description="Number of live CCTV cameras to capture & analyze per run.",
        ),
        "sync_catalogs": Param(
            True,
            type="boolean",
            description="Refresh traffic meters and reprojected WGS84 camera catalogs.",
        ),
    },
    default_args={
        "owner": "mlops",
        "retries": 1,
        "retry_delay": timedelta(minutes=2),
    },
)
def ingest_multimodal_enrichment_dag() -> None:
    @task(multiple_outputs=False)
    def sync_catalogs(**context: Any) -> dict[str, int]:
        from traffic_mlops.ingestion.enrichment_loader import EnrichmentLoader

        loader = EnrichmentLoader()
        if not bool(context["params"].get("sync_catalogs", True)):
            loader.ensure_v2_tables()
            return {"meters_synced": 0, "cameras_synced": 0}

        meters_count = loader.sync_meters(max_pages=40)
        cameras_count = loader.sync_cameras(max_pages=30)
        return {"meters_synced": meters_count, "cameras_synced": cameras_count}

    @task(multiple_outputs=False)
    def ingest_weather(catalog_info: dict[str, int], **context: Any) -> dict[str, Any]:
        from traffic_mlops.ingestion.enrichment_loader import EnrichmentLoader

        days = int(context["params"].get("weather_days", 3))
        ds = context.get("ds")
        end_dt = date.fromisoformat(ds) if ds else date.today()
        start_dt = end_dt - timedelta(days=max(days - 1, 0))
        rows = EnrichmentLoader().ingest_weather_range(start_dt, end_dt)
        return {**catalog_info, "weather_rows": rows}

    @task(multiple_outputs=False)
    def ingest_flows(catalog_info: dict[str, int], **context: Any) -> dict[str, Any]:
        from traffic_mlops.ingestion.enrichment_loader import EnrichmentLoader

        flow_pages = int(context["params"].get("flow_pages", 10))
        ds = context.get("ds")
        target_dt = date.fromisoformat(ds) if ds else date.today()
        loader = EnrichmentLoader()
        rows = loader.ingest_flows_for_date(target_dt, max_pages=flow_pages)
        active_rows = loader.backfill_active_flows(days=1, end_date=target_dt, skip_existing=False)
        return {"flow_rows": rows, "active_speed_rows": active_rows}

    @task(multiple_outputs=False)
    def capture_camera_cv(catalog_info: dict[str, int], **context: Any) -> dict[str, Any]:
        from traffic_mlops.ingestion.enrichment_loader import EnrichmentLoader

        limit = int(context["params"].get("camera_sample_limit", 20))
        rows = EnrichmentLoader().capture_and_analyze_cameras(limit=limit, save_to_minio=True)
        return {"camera_cv_rows": rows}

    @task(multiple_outputs=False)
    def summarize_enrichment(
        weather_res: dict[str, Any],
        flow_res: dict[str, Any],
        camera_res: dict[str, Any],
    ) -> dict[str, Any]:
        summary = {
            **weather_res,
            **flow_res,
            **camera_res,
        }
        logger.info("Multimodal enrichment run summary: %s", summary)
        return summary

    catalogs = sync_catalogs()
    w_res = ingest_weather(catalogs)
    f_res = ingest_flows(catalogs)
    c_res = capture_camera_cv(catalogs)
    summarize_enrichment(w_res, f_res, c_res)


ingest_multimodal_enrichment_dag()
