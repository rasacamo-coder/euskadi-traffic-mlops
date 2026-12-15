"""Airflow DAG 04: Poll active incidences every 10 min and capture t0 CCTV/YOLO snapshots."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any

from airflow.decorators import dag, task
from airflow.models.param import Param

logger = logging.getLogger(__name__)


@dag(
    dag_id="04_capture_live_snapshots",
    description=(
        "Detect new unplanned Open Data Euskadi incidences every 10 min and capture initial "
        "t0 CCTV frames + YOLOv8n vehicle counts into MinIO and PostgreSQL."
    ),
    schedule="*/10 * * * *",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["mlops", "vision", "snapshots", "open-data-euskadi"],
    params={
        "max_pages": Param(
            35,
            type="integer",
            minimum=1,
            maximum=50,
            description="Maximum daily pages fetched from Open Data Euskadi (20 records/page).",
        ),
        "max_km": Param(
            3.0,
            type="number",
            minimum=0.5,
            maximum=15.0,
            description="Maximum Haversine search radius (km) for active CCTV camera.",
        ),
        "max_captures_per_run": Param(
            25,
            type="integer",
            minimum=1,
            maximum=100,
            description="Maximum new incidences to snapshot per scheduled execution.",
        ),
        "unplanned_only": Param(
            True,
            type="boolean",
            description="If True, capture only unplanned alerts (Accidente, Seguridad vial, etc.).",
        ),
        "retention_days": Param(
            30,
            type="integer",
            minimum=1,
            maximum=365,
            description="MinIO object expiration in days for snapshot JPEGs.",
        ),
    },
    default_args={
        "owner": "mlops",
        "retries": 1,
        "retry_delay": timedelta(minutes=1),
    },
)
def capture_live_snapshots_dag() -> None:
    @task(multiple_outputs=False)
    def capture_first_seen_snapshots(**context: Any) -> dict[str, Any]:
        from traffic_mlops.ingestion.snapshots import SnapshotCaptureService

        params = context["params"]
        summary = SnapshotCaptureService().capture_new_incidences(
            max_pages=int(params.get("max_pages", 35)),
            max_km=float(params.get("max_km", 3.0)),
            max_captures_per_run=int(params.get("max_captures_per_run", 25)),
            unplanned_only=bool(params.get("unplanned_only", True)),
            retention_days=int(params.get("retention_days", 30)),
        )
        logger.info("DAG 04 snapshot capture result: %s", summary)
        return summary

    @task(multiple_outputs=False)
    def collect_datex2_situations() -> dict[str, Any]:
        from traffic_mlops.ingestion.datex2_client import Datex2CollectorService

        summary = Datex2CollectorService().collect_snapshot()
        logger.info("DAG 04 DT-GV DATEX II snapshot result: %s", summary)
        return summary

    capture_first_seen_snapshots()
    collect_datex2_situations()


capture_live_snapshots_dag()
