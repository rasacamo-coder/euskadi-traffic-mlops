"""Model loading from MLflow Model Registry and prediction logging to PostgreSQL."""

from __future__ import annotations

import logging
import os
from datetime import UTC, datetime
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from traffic_mlops.config import Settings, get_settings

logger = logging.getLogger(__name__)


class ServingState:
    """Holds the active scikit-learn pipeline loaded from MLflow and DB logging engine."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.model: Any = None
        self.model_version: str | None = None
        self.run_id: str | None = None
        self.metrics: dict[str, float] = {}
        self.loaded_at: str | None = None
        self._engine: Engine | None = None

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    @property
    def engine(self) -> Engine:
        if self._engine is None:
            self._engine = create_engine(self.settings.dw_sqlalchemy_url, pool_pre_ping=True)
        return self._engine

    def load_champion_model(self) -> bool:
        """Load the registered model pointed to by @champion from MLflow Model Registry."""
        os.environ["MLFLOW_S3_ENDPOINT_URL"] = self.settings.minio_endpoint
        os.environ["AWS_ACCESS_KEY_ID"] = self.settings.aws_access_key_id
        os.environ["AWS_SECRET_ACCESS_KEY"] = self.settings.aws_secret_access_key
        os.environ["AWS_DEFAULT_REGION"] = self.settings.aws_default_region

        mlflow.set_tracking_uri(self.settings.mlflow_tracking_uri)
        client = MlflowClient(tracking_uri=self.settings.mlflow_tracking_uri)

        model_name = self.settings.mlflow_model_name
        alias = self.settings.mlflow_model_alias
        model_uri = f"models:/{model_name}@{alias}"

        try:
            mv = client.get_model_version_by_alias(model_name, alias)
            run = client.get_run(mv.run_id)
            loaded_model = mlflow.sklearn.load_model(model_uri)

            self.model = loaded_model
            self.model_version = str(mv.version)
            self.run_id = mv.run_id
            self.metrics = {k: float(v) for k, v in run.data.metrics.items()}
            self.loaded_at = datetime.now(UTC).isoformat()

            logger.info(
                "Loaded model %s@%s (v%s, run_id=%s)",
                model_name,
                alias,
                self.model_version,
                self.run_id,
            )
            return True
        except Exception as exc:
            logger.warning("Unable to load model %s: %s", model_uri, exc)
            return False

    def log_predictions(self, rows: list[dict[str, Any]]) -> None:
        """Persist inference logs to monitoring.prediction_logs for Evidently & Grafana."""
        if not rows:
            return

        insert_sql = text(
            """
            INSERT INTO monitoring.prediction_logs (
                model_name, model_version, predicted_class, predicted_proba, latency_ms,
                incidence_type, cause, province, road, city_town, direction,
                latitude, longitude, pk_start, pk_end, hour, day_of_week, month,
                is_weekend, request_source
            ) VALUES (
                :model_name, :model_version, :predicted_class, :predicted_proba, :latency_ms,
                :incidence_type, :cause, :province, :road, :city_town, :direction,
                :latitude, :longitude, :pk_start, :pk_end, :hour, :day_of_week, :month,
                :is_weekend, :request_source
            )
            """
        )
        try:
            with self.engine.begin() as conn:
                conn.execute(insert_sql, rows)
        except Exception as exc:
            logger.warning("Failed to log predictions to PostgreSQL: %s", exc)


def align_features_for_model(model: Any, features_df: pd.DataFrame) -> pd.DataFrame:
    """Align feature columns to a model's expected schema (v1<->v2 compatibility)."""
    expected_cols = getattr(model, "feature_names_in_", None)
    if expected_cols is None:
        return features_df

    expected_list = [str(col) for col in expected_cols]
    aligned = features_df.copy()
    for col in expected_list:
        if col not in aligned.columns:
            aligned[col] = np.nan
    return aligned[expected_list]


def predict_dataframe(
    model: Any,
    features_df: pd.DataFrame,
) -> tuple[list[str], list[dict[str, float]], list[float]]:
    """Run prediction and class probability extraction on an engineered feature DataFrame."""
    aligned_df = align_features_for_model(model, features_df)
    preds = [str(p) for p in model.predict(aligned_df)]
    classes = [str(c) for c in getattr(model, "classes_", sorted(set(preds)))]

    probas_list: list[dict[str, float]] = []
    confidences: list[float] = []

    if hasattr(model, "predict_proba"):
        raw_probas = model.predict_proba(aligned_df)
        for row_probs in raw_probas:
            prob_map = {cls: round(float(p), 4) for cls, p in zip(classes, row_probs, strict=False)}
            probas_list.append(prob_map)
            confidences.append(round(float(max(row_probs)), 4))
    else:
        for pred in preds:
            probas_list.append({pred: 1.0})
            confidences.append(1.0)

    return preds, probas_list, confidences
