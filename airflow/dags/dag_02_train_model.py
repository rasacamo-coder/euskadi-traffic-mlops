"""Airflow DAG 02: Train candidate scikit-learn models, log to MLflow, and promote @champion."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any

from airflow.decorators import dag, task
from airflow.models.param import Param

logger = logging.getLogger(__name__)


@dag(
    dag_id="02_train_and_register_model",
    description=(
        "Train traffic severity models, track in MLflow/MinIO, promote @champion, reload FastAPI."
    ),
    schedule="@weekly",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["mlops", "training", "mlflow", "scikit-learn"],
    params={
        "lookback_days": Param(
            60,
            type="integer",
            minimum=7,
            maximum=730,
            description=(
                "Sliding window in days for training (60d balances volume & seasonal recency)."
            ),
        ),
        "min_improvement": Param(
            0.0,
            type="number",
            minimum=0.0,
            maximum=0.5,
            description="Minimum F1-macro improvement required to replace current @champion.",
        ),
    },
    default_args={
        "owner": "mlops",
        "retries": 1,
        "retry_delay": timedelta(minutes=3),
    },
)
def train_and_register_model_dag() -> None:
    @task(multiple_outputs=False)
    def train_and_evaluate(**context: Any) -> dict[str, Any]:
        from traffic_mlops.ingestion.enrichment_loader import EnrichmentLoader
        from traffic_mlops.ingestion.loader import TrafficDataLoader
        from traffic_mlops.training.train import train_and_register

        params = context["params"]
        lookback_days = int(params.get("lookback_days", 60))
        min_improvement = float(params.get("min_improvement", 0.0))

        try:
            df = EnrichmentLoader().load_enriched_labeled_dataframe(lookback_days=lookback_days)
        except Exception as exc:
            logger.warning("EnrichmentLoader failed (%s); falling back to base DW.", exc)
            df = TrafficDataLoader().load_labeled_dataframe(lookback_days=lookback_days)
        logger.info("Loaded %s labeled rows from PostgreSQL for training.", len(df))

        outcome = train_and_register(
            df=df,
            use_mlflow=True,
            min_improvement=min_improvement,
        )
        logger.info("Training outcome: %s", outcome)
        return outcome

    @task(multiple_outputs=False)
    def reload_serving_api(outcome: dict[str, Any]) -> dict[str, Any]:
        import requests

        from traffic_mlops.config import get_settings

        if not outcome.get("promoted_to_champion"):
            logger.info("Model was not promoted to @champion; skipping API reload.")
            return {"reloaded": False, "reason": "not_promoted"}

        settings = get_settings()
        reload_url = f"{settings.api_base_url.rstrip('/')}/reload-model"
        try:
            resp = requests.post(reload_url, timeout=15)
            resp.raise_for_status()
            logger.info("FastAPI reloaded @champion successfully: %s", resp.json())
            return {"reloaded": True, "response": resp.json()}
        except Exception as exc:
            logger.warning("Could not reload FastAPI at %s (%s). Continuing.", reload_url, exc)
            return {"reloaded": False, "reason": str(exc)}

    training_result = train_and_evaluate()
    reload_serving_api(training_result)


train_and_register_model_dag()
