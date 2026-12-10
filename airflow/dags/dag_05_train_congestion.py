"""Airflow DAG 05: Backfill active speed meters & train traffic congestion/speed regressor."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any

from airflow.decorators import dag, task
from airflow.models.param import Param

logger = logging.getLogger(__name__)


@dag(
    dag_id="05_train_congestion_model",
    description=(
        "Backfill active speed sensors, train congestion regressor in MLflow, reload FastAPI."
    ),
    schedule="@weekly",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["mlops", "congestion", "speed", "mlflow", "scikit-learn"],
    params={
        "backfill_days": Param(
            7,
            type="integer",
            minimum=0,
            maximum=60,
            description="Days of active meter flows to backfill before training.",
        ),
        "lookback_days": Param(
            45,
            type="integer",
            minimum=7,
            maximum=365,
            description="Training window in days for speed/congestion regression.",
        ),
    },
    default_args={
        "owner": "mlops",
        "retries": 1,
        "retry_delay": timedelta(minutes=2),
    },
)
def train_congestion_model_dag() -> None:
    @task(multiple_outputs=False)
    def backfill_flows(**context: Any) -> dict[str, int]:
        from traffic_mlops.ingestion.enrichment_loader import EnrichmentLoader

        days = int(context["params"].get("backfill_days", 7))
        loader = EnrichmentLoader()
        if days <= 0:
            loader.ensure_v2_tables()
            return {"backfilled_flow_rows": 0}
        rows = loader.backfill_active_flows(days=days, skip_existing=True)
        return {"backfilled_flow_rows": rows}

    @task(multiple_outputs=False)
    def train_congestion(backfill_info: dict[str, int], **context: Any) -> dict[str, Any]:
        from traffic_mlops.ingestion.enrichment_loader import EnrichmentLoader
        from traffic_mlops.training.train_congestion import train_congestion_model

        lookback_days = int(context["params"].get("lookback_days", 45))
        df = EnrichmentLoader().load_flows_training_dataframe(lookback_days=lookback_days)
        logger.info("Loaded %s flow+speed rows for congestion training.", len(df))

        outcome = train_congestion_model(df=df, use_mlflow=True)
        compact = {k: v for k, v in outcome.items() if k != "meter_profiles"}
        compact["backfilled_flow_rows"] = backfill_info.get("backfilled_flow_rows", 0)
        logger.info("Congestion training outcome: %s", compact)
        return compact

    @task(multiple_outputs=False)
    def reload_serving_api(outcome: dict[str, Any]) -> dict[str, Any]:
        import requests

        from traffic_mlops.config import get_settings

        if not outcome.get("promoted_to_champion"):
            return {"reloaded": False, "reason": "not_promoted"}

        reload_url = f"{get_settings().api_base_url.rstrip('/')}/reload-model"
        try:
            resp = requests.post(reload_url, timeout=15)
            resp.raise_for_status()
            return {"reloaded": True, "response": resp.json()}
        except Exception as exc:
            logger.warning("Could not reload FastAPI at %s (%s).", reload_url, exc)
            return {"reloaded": False, "reason": str(exc)}

    flow_info = backfill_flows()
    training_outcome = train_congestion(flow_info)
    reload_serving_api(training_outcome)


train_congestion_model_dag()
