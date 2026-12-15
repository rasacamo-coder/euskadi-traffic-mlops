"""Airflow DAG 01: Daily ingestion & configurable backfill from Open Data Euskadi Traffic API."""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta
from typing import Any

from airflow.decorators import dag, task
from airflow.models.param import Param

logger = logging.getLogger(__name__)


@dag(
    dag_id="01_ingest_traffic_euskadi",
    description="Ingest Open Data Euskadi traffic incidences into MinIO (raw) and PostgreSQL (DW).",
    schedule="0 1 * * *",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["mlops", "ingestion", "open-data-euskadi"],
    params={
        "backfill_days": Param(
            1,
            type="integer",
            minimum=1,
            maximum=730,
            description=(
                "Number of days ending on logical date to ingest (e.g. 365 for 1-year backfill)."
            ),
        ),
        "max_pages_per_day": Param(
            15,
            type="integer",
            minimum=1,
            maximum=50,
            description="Max paginated API pages per day (20 records/page).",
        ),
        "workers": Param(
            4,
            type="integer",
            minimum=1,
            maximum=8,
            description="Parallel HTTP workers for multi-day backfills.",
        ),
        "skip_existing_days": Param(
            False,
            type="boolean",
            description="Skip dates already present in PostgreSQL during large backfills.",
        ),
    },
    default_args={
        "owner": "mlops",
        "retries": 2,
        "retry_delay": timedelta(minutes=2),
    },
)
def ingest_traffic_euskadi_dag() -> None:
    @task(multiple_outputs=False)
    def ingest_to_lake_and_warehouse(**context: Any) -> dict[str, Any]:
        from traffic_mlops.ingestion.loader import TrafficDataLoader

        params = context["params"]
        backfill_days = int(params.get("backfill_days", 1))
        max_pages = int(params.get("max_pages_per_day", 15))
        workers = int(params.get("workers", 4))
        skip_existing = bool(params.get("skip_existing_days", False))
        ds = context.get("ds")
        end_dt = date.fromisoformat(ds) if ds else date.today()

        loader = TrafficDataLoader()
        if backfill_days > 1:
            summaries = loader.backfill_last_n_days(
                days=backfill_days,
                end_date=end_dt,
                max_pages_per_day=max_pages,
                workers=workers,
                skip_existing_days=skip_existing,
            )
        else:
            summaries = [loader.ingest_date(end_dt, max_pages=max_pages)]

        total_fetched = sum(s["fetched"] for s in summaries)
        total_upserted = sum(s["upserted"] for s in summaries)
        logger.info(
            "Ingestion summary: days=%s fetched=%s upserted=%s",
            len(summaries),
            total_fetched,
            total_upserted,
        )
        return {
            "days_processed": len(summaries),
            "total_fetched": total_fetched,
            "total_upserted": total_upserted,
        }

    @task(multiple_outputs=False)
    def ingest_weather(summary: dict[str, Any], **context: Any) -> dict[str, Any]:
        from traffic_mlops.ingestion.loader import TrafficDataLoader

        backfill_days = int(context["params"].get("backfill_days", 1))
        ds = context.get("ds")
        end_dt = date.fromisoformat(ds) if ds else date.today()
        start_dt = end_dt - timedelta(days=max(backfill_days - 1, 0))
        weather_rows = TrafficDataLoader().ingest_weather_range(start_dt, end_dt)
        return {**summary, "weather_rows_upserted": weather_rows}

    @task(multiple_outputs=False)
    def validate_warehouse_data(summary: dict[str, Any]) -> dict[str, Any]:
        from traffic_mlops.ingestion.loader import TrafficDataLoader

        loader = TrafficDataLoader()
        df = loader.load_labeled_dataframe(lookback_days=365)
        class_dist = df["severity_label"].value_counts().to_dict() if not df.empty else {}
        result = {
            **summary,
            "labeled_rows_365d": int(len(df)),
            "class_distribution": class_dist,
        }
        logger.info("Warehouse validation: %s", result)
        return result

    ingestion_summary = ingest_to_lake_and_warehouse()
    weather_summary = ingest_weather(ingestion_summary)
    validate_warehouse_data(weather_summary)


ingest_traffic_euskadi_dag()
