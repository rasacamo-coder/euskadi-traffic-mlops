"""Training pipeline with scikit-learn, MLflow tracking, and Model Registry promotion."""

from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models.signature import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from traffic_mlops.config import Settings, get_settings
from traffic_mlops.features.preprocessing import build_preprocessor, extract_features
from traffic_mlops.ingestion.loader import TrafficDataLoader
from traffic_mlops.training.evaluate import (
    build_evaluation_summary,
    compute_classification_metrics,
    should_promote_champion,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")


@dataclass
class TrainingCandidateResult:
    model_name: str
    pipeline: Pipeline
    metrics: dict[str, float]
    summary: dict[str, Any]
    run_id: str | None = None


def build_candidate_models(random_state: int = 42) -> dict[str, Any]:
    """Return candidate scikit-learn classifiers to compare in MLflow."""
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=random_state,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=16,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=8,
            learning_rate=0.08,
            class_weight="balanced",
            random_state=random_state,
        ),
    }


def split_train_validation(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, str]:
    """Prefer chronological 80/20 split; fallback to stratified split if classes are missing."""
    n = len(X)
    split_idx = int(n * (1.0 - test_size))
    X_train_t, X_val_t = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train_t, y_val_t = y.iloc[:split_idx], y.iloc[split_idx:]

    if set(y_train_t.unique()) == set(y.unique()) and len(y_val_t.unique()) >= 2:
        return X_train_t, X_val_t, y_train_t, y_val_t, "chronological"

    min_class_count = int(y.value_counts().min())
    stratify = y if min_class_count >= 2 else None
    X_tr, X_va, y_tr, y_va = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )
    return X_tr, X_va, y_tr, y_va, "stratified"


def _configure_mlflow_env(settings: Settings) -> None:
    os.environ["MLFLOW_S3_ENDPOINT_URL"] = settings.minio_endpoint
    os.environ["AWS_ACCESS_KEY_ID"] = settings.aws_access_key_id
    os.environ["AWS_SECRET_ACCESS_KEY"] = settings.aws_secret_access_key
    os.environ["AWS_DEFAULT_REGION"] = settings.aws_default_region
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)


def _get_current_champion_f1(client: MlflowClient, model_name: str, alias: str) -> float | None:
    try:
        mv = client.get_model_version_by_alias(model_name, alias)
        run = client.get_run(mv.run_id)
        return float(run.data.metrics.get("f1_macro")) if "f1_macro" in run.data.metrics else None
    except Exception:
        return None


def train_and_register(
    df: pd.DataFrame,
    settings: Settings | None = None,
    use_mlflow: bool = True,
    min_improvement: float = 0.0,
) -> dict[str, Any]:
    """Train candidate models on labeled DataFrame, log to MLflow, and promote champion."""
    settings = settings or get_settings()

    labeled = df.dropna(subset=["severity_label"]).copy()
    if len(labeled) < 30:
        raise ValueError(f"Not enough labeled records to train (found {len(labeled)}, minimum 30).")

    # Filter ultra-rare classes with < 2 samples to keep training/CV well-defined
    class_counts = labeled["severity_label"].value_counts()
    valid_classes = class_counts[class_counts >= 2].index.tolist()
    labeled = labeled[labeled["severity_label"].isin(valid_classes)].reset_index(drop=True)
    if labeled["severity_label"].nunique() < 2:
        raise ValueError("Need at least 2 distinct severity classes with >=2 samples to train.")

    X = extract_features(labeled)
    y = labeled["severity_label"].astype(str)

    X_train, X_val, y_train, y_val, split_strategy = split_train_validation(X, y)
    logger.info(
        "Training on %s rows, validating on %s rows (split=%s, classes=%s)",
        len(X_train),
        len(X_val),
        split_strategy,
        sorted(y.unique().tolist()),
    )

    if use_mlflow:
        _configure_mlflow_env(settings)

    candidates = build_candidate_models()
    results: list[TrainingCandidateResult] = []

    for candidate_name, estimator in candidates.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_val)
        classes = list(pipe.classes_)
        y_proba = pipe.predict_proba(X_val) if hasattr(pipe, "predict_proba") else None

        metrics = compute_classification_metrics(y_val, y_pred, y_proba=y_proba, classes=classes)
        summary = build_evaluation_summary(y_val, y_pred, classes=classes)

        run_id: str | None = None
        if use_mlflow:
            with mlflow.start_run(run_name=candidate_name) as run:
                run_id = run.info.run_id
                mlflow.log_params(
                    {
                        "candidate_model": candidate_name,
                        "split_strategy": split_strategy,
                        "n_train": len(X_train),
                        "n_val": len(X_val),
                        "n_features": X.shape[1],
                        "classes": ",".join(classes),
                    }
                )
                mlflow.log_metrics(metrics)

                with tempfile.TemporaryDirectory() as tmpdir:
                    summary_path = Path(tmpdir) / "evaluation_summary.json"
                    summary_path.write_text(
                        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
                    )
                    mlflow.log_artifact(str(summary_path), artifact_path="evaluation")

                signature = infer_signature(X_train.head(5), pipe.predict(X_train.head(5)))
                mlflow.sklearn.log_model(
                    sk_model=pipe,
                    artifact_path="model",
                    signature=signature,
                    input_example=X_train.head(3),
                )

        logger.info("Candidate %s -> metrics=%s", candidate_name, metrics)
        results.append(
            TrainingCandidateResult(
                model_name=candidate_name,
                pipeline=pipe,
                metrics=metrics,
                summary=summary,
                run_id=run_id,
            )
        )

    best = max(results, key=lambda r: r.metrics["f1_macro"])
    promoted = False
    registered_version: str | None = None
    previous_champion_f1: float | None = None

    if use_mlflow and best.run_id is not None:
        client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
        previous_champion_f1 = _get_current_champion_f1(
            client, settings.mlflow_model_name, settings.mlflow_model_alias
        )
        model_uri = f"runs:/{best.run_id}/model"
        mv = mlflow.register_model(model_uri=model_uri, name=settings.mlflow_model_name)
        registered_version = str(mv.version)

        promoted = should_promote_champion(
            candidate_score=best.metrics["f1_macro"],
            current_champion_score=previous_champion_f1,
            min_improvement=min_improvement,
        )
        if promoted:
            client.set_registered_model_alias(
                name=settings.mlflow_model_name,
                alias=settings.mlflow_model_alias,
                version=registered_version,
            )
            logger.info(
                "Promoted %s v%s (%s, f1_macro=%.4f) to @%s (prev=%s)",
                settings.mlflow_model_name,
                registered_version,
                best.model_name,
                best.metrics["f1_macro"],
                settings.mlflow_model_alias,
                previous_champion_f1,
            )
        else:
            logger.info(
                "Challenger %s v%s (f1_macro=%.4f) did NOT beat @%s (f1_macro=%.4f)",
                settings.mlflow_model_name,
                registered_version,
                best.metrics["f1_macro"],
                settings.mlflow_model_alias,
                previous_champion_f1,
            )

    return {
        "best_model": best.model_name,
        "best_metrics": best.metrics,
        "best_run_id": best.run_id,
        "registered_version": registered_version,
        "promoted_to_champion": promoted,
        "previous_champion_f1": previous_champion_f1,
        "all_candidates": {r.model_name: r.metrics for r in results},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Euskadi traffic severity models.")
    parser.add_argument("--lookback-days", type=int, default=60)
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--min-improvement", type=float, default=0.0)
    args = parser.parse_args()

    loader = TrafficDataLoader()
    df = loader.load_labeled_dataframe(lookback_days=args.lookback_days)
    outcome = train_and_register(
        df,
        use_mlflow=not args.no_mlflow,
        min_improvement=args.min_improvement,
    )
    print(json.dumps(outcome, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
