"""Airflow DAG 03: Run Evidently drift analysis, store HTML in MinIO & metrics in PostgreSQL."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any

from airflow.decorators import dag, task
from airflow.models.param import Param

logger = logging.getLogger(__name__)


@dag(
    dag_id="03_monitor_data_drift",
    description="Compute Evidently data drift reports and persist metrics for Grafana dashboards.",
    schedule="0 2 * * *",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["mlops", "monitoring", "evidently", "grafana"],
    params={
        "reference_days": Param(
            45,
            type="integer",
            minimum=7,
            maximum=180,
            description="Reference window size in days.",
        ),
        "current_days": Param(
            7,
            type="integer",
            minimum=1,
            maximum=30,
            description="Recent window size in days compared against reference.",
        ),
        "simulate_drift": Param(
            False,
            type="boolean",
            description="Inject synthetic drift into current window (useful for live demo).",
        ),
    },
    default_args={
        "owner": "mlops",
        "retries": 1,
        "retry_delay": timedelta(minutes=2),
    },
)
def monitor_data_drift_dag() -> None:
    @task(multiple_outputs=False)
    def run_drift_analysis(**context: Any) -> dict[str, Any]:
        from traffic_mlops.monitoring.drift import run_drift_monitoring

        params = context["params"]
        summary = run_drift_monitoring(
            reference_days=int(params.get("reference_days", 45)),
            current_days=int(params.get("current_days", 7)),
            simulate_drift=bool(params.get("simulate_drift", False)),
        )
        logger.info("Evidently drift summary: %s", summary)
        return summary

    @task
    def evaluate_drift_alert(summary: dict[str, Any]) -> str:
        if summary.get("dataset_drift"):
            msg = (
                f"DRIFT DETECTED: drift_share={summary['drift_share']:.2f} "
                f"({summary['n_drifted_columns']}/{summary['n_total_columns']} columns). "
                f"Report: {summary.get('report_s3_uri')}"
            )
            logger.warning(msg)
            return msg
        msg = (
            f"No dataset drift detected: drift_share={summary['drift_share']:.2f}. "
            f"Report: {summary.get('report_s3_uri')}"
        )
        logger.info(msg)
        return msg

    drift_summary = run_drift_analysis()
    evaluate_drift_alert(drift_summary)


monitor_data_drift_dag()
