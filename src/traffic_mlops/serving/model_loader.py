"""Model loading from MLflow Model Registry and prediction logging to PostgreSQL."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from traffic_mlops.config import Settings, get_settings
from traffic_mlops.vision.camera_cv import haversine_km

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
        self.congestion_model: Any = None
        self.congestion_version: str | None = None
        self.congestion_run_id: str | None = None
        self.congestion_metrics: dict[str, float] = {}
        self.meter_profiles: dict[str, dict[str, Any]] = {}
        self._engine: Engine | None = None

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    @property
    def is_congestion_loaded(self) -> bool:
        return self.congestion_model is not None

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

    def load_congestion_model(self) -> bool:
        """Load @champion speed/congestion regressor and meter profiles from MLflow."""
        os.environ["MLFLOW_S3_ENDPOINT_URL"] = self.settings.minio_endpoint
        os.environ["AWS_ACCESS_KEY_ID"] = self.settings.aws_access_key_id
        os.environ["AWS_SECRET_ACCESS_KEY"] = self.settings.aws_secret_access_key
        os.environ["AWS_DEFAULT_REGION"] = self.settings.aws_default_region

        mlflow.set_tracking_uri(self.settings.mlflow_tracking_uri)
        client = MlflowClient(tracking_uri=self.settings.mlflow_tracking_uri)
        model_name = self.settings.mlflow_congestion_model_name
        alias = self.settings.mlflow_model_alias
        model_uri = f"models:/{model_name}@{alias}"

        try:
            mv = client.get_model_version_by_alias(model_name, alias)
            run = client.get_run(mv.run_id)
            loaded = mlflow.sklearn.load_model(model_uri)

            profiles: dict[str, dict[str, Any]] = {}
            try:
                with tempfile.TemporaryDirectory() as tmpdir:
                    local_prof = mlflow.artifacts.download_artifacts(
                        artifact_uri=f"runs:/{mv.run_id}/meter_profiles.json",
                        dst_path=tmpdir,
                    )
                    profiles = json.loads(Path(local_prof).read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Could not download meter_profiles.json (%s).", exc)

            self.congestion_model = loaded
            self.congestion_version = str(mv.version)
            self.congestion_run_id = mv.run_id
            self.congestion_metrics = {k: float(v) for k, v in run.data.metrics.items()}
            self.meter_profiles = profiles
            logger.info("Loaded congestion model %s@%s (v%s)", model_name, alias, mv.version)
            return True
        except Exception as exc:
            logger.info("No @%s congestion model available (%s).", alias, exc)
            return False

    def find_nearest_profiled_meter(
        self,
        lat: float | None,
        lon: float | None,
        max_km: float = 5.0,
    ) -> tuple[str, float] | None:
        """Locate closest speed sensor in `meter_profiles` within `max_km`."""
        if (
            not self.meter_profiles
            or lat is None
            or lon is None
            or (isinstance(lat, float) and np.isnan(lat))
            or (isinstance(lon, float) and np.isnan(lon))
        ):
            return None

        best_mid: str | None = None
        best_dist = float("inf")
        for mid, prof in self.meter_profiles.items():
            mlat = prof.get("latitude")
            mlon = prof.get("longitude")
            if mlat is None or mlon is None:
                continue
            d = haversine_km(float(lat), float(lon), float(mlat), float(mlon))
            if d < best_dist:
                best_dist = d
                best_mid = mid

        if best_mid is None or best_dist > max_km:
            return None
        return best_mid, round(best_dist, 3)

    def predict_congestion_rows(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Score one or more congestion query dicts with the loaded @champion regressor."""
        if not self.is_congestion_loaded:
            raise RuntimeError("Congestion model is not loaded.")

        from traffic_mlops.training.train_congestion import (
            classify_congestion_level,
            extract_congestion_features,
        )

        df_in = pd.DataFrame(rows)
        ff_map = {
            k: float(v.get("free_flow_speed_kmh", 30.0)) for k, v in self.meter_profiles.items()
        }
        feats = extract_congestion_features(df_in, free_flow_map=ff_map)
        preds = self.congestion_model.predict(feats)

        out: list[dict[str, Any]] = []
        for idx, pred_spd in enumerate(preds):
            mid = str(rows[idx]["meter_id"])
            prof = self.meter_profiles.get(mid, {})
            ff_spd = float(
                prof.get("free_flow_speed_kmh") or feats.iloc[idx]["meter_free_flow_kmh"]
            )
            pred_clamped = max(1.0, round(float(pred_spd), 1))
            idx_val, level = classify_congestion_level(pred_clamped, ff_spd)
            out.append(
                {
                    "meter_id": mid,
                    "description": prof.get("description"),
                    "province": prof.get("province"),
                    "predicted_speed_kmh": pred_clamped,
                    "free_flow_speed_kmh": round(ff_spd, 1),
                    "congestion_index": idx_val,
                    "congestion_level": level,
                    "model_version": self.congestion_version or "unknown",
                }
            )
        return out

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
