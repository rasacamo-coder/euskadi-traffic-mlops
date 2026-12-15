"""Training pipeline with Walk-Forward CV, MLflow tracking, and 3-rule zero-leakage promotion."""

from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models.signature import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit, train_test_split
from sklearn.pipeline import Pipeline

from traffic_mlops.config import Settings, get_settings
from traffic_mlops.features.preprocessing import (
    OSM_NUMERIC_FEATURES,
    WEATHER_FEATURES,
    build_preprocessor,
    extract_features,
)
from traffic_mlops.ingestion.loader import TrafficDataLoader
from traffic_mlops.serving.model_loader import (
    align_features_for_model,
    compute_semantic_permutation_importances,
)
from traffic_mlops.training.evaluate import (
    build_evaluation_summary,
    compute_classification_metrics,
    decide_champion_promotion,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")

MIN_CLEAN_FUTURE_ROWS = 30


@dataclass
class TrainingCandidateResult:
    model_name: str
    pipeline: Pipeline
    metrics: dict[str, float]
    summary: dict[str, Any]
    permutation_importances: dict[str, float]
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
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Index, pd.Index, str]:
    """Prefer chronological 80/20 split; fallback to stratified split if classes are missing."""
    n = len(X)
    split_idx = int(n * (1.0 - test_size))
    X_train_t, X_val_t = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train_t, y_val_t = y.iloc[:split_idx], y.iloc[split_idx:]

    if set(y_train_t.unique()) == set(y.unique()) and len(y_val_t.unique()) >= 2:
        return (
            X_train_t,
            X_val_t,
            y_train_t,
            y_val_t,
            X_train_t.index,
            X_val_t.index,
            "chronological",
        )

    min_class_count = int(y.value_counts().min())
    stratify = y if min_class_count >= 2 else None
    X_tr, X_va, y_tr, y_va = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )
    return X_tr, X_va, y_tr, y_va, X_tr.index, X_va.index, "stratified"


def compute_walk_forward_cv(
    X: pd.DataFrame,
    y: pd.Series,
    estimator: Any,
    n_splits: int = 4,
) -> dict[str, float]:
    """Evaluate chronological generalization using expanding-window Walk-Forward CV."""
    if len(X) < (n_splits + 2) * 10:
        return {}

    tscv = TimeSeriesSplit(n_splits=n_splits)
    fold_f1_scores: list[float] = []
    fold_bal_acc_scores: list[float] = []

    for train_idx, val_idx in tscv.split(X):
        y_tr = y.iloc[train_idx]
        y_va = y.iloc[val_idx]
        if y_tr.nunique() < 2 or y_va.nunique() < 2:
            continue

        fold_pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", clone(estimator)),
            ]
        )
        fold_pipe.fit(X.iloc[train_idx], y_tr)
        preds = fold_pipe.predict(X.iloc[val_idx])
        fold_metrics = compute_classification_metrics(y_va, preds)
        fold_f1_scores.append(fold_metrics["f1_macro"])
        fold_bal_acc_scores.append(fold_metrics["balanced_accuracy"])

    if not fold_f1_scores:
        return {}

    return {
        "cv_f1_macro_mean": float(np.mean(fold_f1_scores)),
        "cv_f1_macro_std": float(np.std(fold_f1_scores)),
        "cv_balanced_accuracy_mean": float(np.mean(fold_bal_acc_scores)),
        "cv_folds_evaluated": float(len(fold_f1_scores)),
    }


def _configure_mlflow_env(settings: Settings) -> None:
    os.environ["MLFLOW_S3_ENDPOINT_URL"] = settings.minio_endpoint
    os.environ["AWS_ACCESS_KEY_ID"] = settings.aws_access_key_id
    os.environ["AWS_SECRET_ACCESS_KEY"] = settings.aws_secret_access_key
    os.environ["AWS_DEFAULT_REGION"] = settings.aws_default_region
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)


def _date_bounds(df: pd.DataFrame) -> tuple[str | None, str | None]:
    if "raw_date" in df.columns and df["raw_date"].notna().any():
        dates = pd.to_datetime(df["raw_date"], errors="coerce").dropna()
        if not dates.empty:
            return dates.min().strftime("%Y-%m-%d"), dates.max().strftime("%Y-%m-%d")
    if "start_date" in df.columns and df["start_date"].notna().any():
        dates = pd.to_datetime(df["start_date"], errors="coerce", utc=True).dropna()
        if not dates.empty:
            return dates.min().strftime("%Y-%m-%d"), dates.max().strftime("%Y-%m-%d")
    return None, None


def _inspect_current_champion(
    client: MlflowClient,
    settings: Settings,
    val_labeled_df: pd.DataFrame,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    candidate_pipeline: Pipeline,
) -> dict[str, Any]:
    """Gather champion metadata and run zero-leakage future duel when >=30 unseen rows exist."""
    model_name = settings.mlflow_model_name
    alias = settings.mlflow_model_alias
    try:
        mv = client.get_model_version_by_alias(model_name, alias)
        run = client.get_run(mv.run_id)
    except Exception as exc:
        logger.info("No active @%s model found (%s).", alias, exc)
        return {"has_existing_champion": False}

    champ_params = run.data.params or {}
    champ_metrics = run.data.metrics or {}
    champ_train_end = champ_params.get("train_end_date")
    if not champ_train_end and mv.creation_timestamp:
        champ_train_end = datetime.fromtimestamp(mv.creation_timestamp / 1000.0, tz=UTC).strftime(
            "%Y-%m-%d"
        )

    champ_cv_f1 = (
        float(champ_metrics["cv_f1_macro_mean"]) if "cv_f1_macro_mean" in champ_metrics else None
    )
    champ_legacy_f1 = float(champ_metrics["f1_macro"]) if "f1_macro" in champ_metrics else None

    clean_future_rows = 0
    champion_clean_future_f1: float | None = None
    candidate_clean_future_f1: float | None = None

    if champ_train_end and "raw_date" in val_labeled_df.columns:
        val_dates = pd.to_datetime(val_labeled_df["raw_date"], errors="coerce").dt.strftime(
            "%Y-%m-%d"
        )
        future_mask = val_dates > champ_train_end
        clean_future_rows = int(future_mask.sum())
        if clean_future_rows >= MIN_CLEAN_FUTURE_ROWS and y_val.loc[future_mask].nunique() >= 2:
            X_future = X_val.loc[future_mask]
            y_future = y_val.loc[future_mask]
            champion_model = mlflow.sklearn.load_model(f"models:/{model_name}@{alias}")
            champ_preds = champion_model.predict(align_features_for_model(champion_model, X_future))
            cand_preds = candidate_pipeline.predict(
                align_features_for_model(candidate_pipeline, X_future)
            )
            champion_clean_future_f1 = compute_classification_metrics(y_future, champ_preds)[
                "f1_macro"
            ]
            candidate_clean_future_f1 = compute_classification_metrics(y_future, cand_preds)[
                "f1_macro"
            ]
            logger.info(
                "Zero-leakage future duel on %s unseen rows (> %s): "
                "challenger f1=%.4f vs @%s v%s f1=%.4f",
                clean_future_rows,
                champ_train_end,
                candidate_clean_future_f1,
                alias,
                mv.version,
                champion_clean_future_f1,
            )
        else:
            logger.info(
                "Only %s strictly future rows after @%s v%s train_end_date=%s "
                "(need >= %s); using Walk-Forward CV comparison instead of leaky holdout duel.",
                clean_future_rows,
                alias,
                mv.version,
                champ_train_end,
                MIN_CLEAN_FUTURE_ROWS,
            )

    return {
        "has_existing_champion": True,
        "champion_version": str(mv.version),
        "champion_feature_set_version": champ_params.get("feature_set_version"),
        "champion_train_end_date": champ_train_end,
        "clean_future_rows": clean_future_rows,
        "champion_clean_future_f1": champion_clean_future_f1,
        "candidate_clean_future_f1": candidate_clean_future_f1,
        "champion_cv_f1": champ_cv_f1,
        "champion_legacy_holdout_f1": champ_legacy_f1,
    }


def train_and_register(
    df: pd.DataFrame,
    settings: Settings | None = None,
    use_mlflow: bool = True,
    min_improvement: float = 0.0,
    allow_schema_upgrade: bool = False,
) -> dict[str, Any]:
    """Train candidates with Walk-Forward CV, log to MLflow, and apply 3-rule promotion gate."""
    settings = settings or get_settings()

    labeled = df.dropna(subset=["severity_label"]).copy()
    if len(labeled) < 30:
        raise ValueError(f"Not enough labeled records to train (found {len(labeled)}, minimum 30).")

    class_counts = labeled["severity_label"].value_counts()
    valid_classes = class_counts[class_counts >= 2].index.tolist()
    labeled = labeled[labeled["severity_label"].isin(valid_classes)].reset_index(drop=True)
    if labeled["severity_label"].nunique() < 2:
        raise ValueError("Need at least 2 distinct severity classes with >=2 samples to train.")

    X = extract_features(labeled)
    y = labeled["severity_label"].astype(str)

    has_weather = bool(X[WEATHER_FEATURES].notna().any().any())
    has_osm = bool(
        (X["osm_highway"] != "DESCONOCIDO").any() or X[OSM_NUMERIC_FEATURES].notna().any().any()
    )
    if has_weather and has_osm:
        feature_set_version = "v3_weather_osm"
    elif has_weather:
        feature_set_version = "v2_weather"
    else:
        feature_set_version = "v1_base"
    coverage_metrics = {
        "weather_coverage_pct": round(float(X["temp_c"].notna().mean() * 100.0), 2),
        "osm_coverage_pct": round(float((X["osm_highway"] != "DESCONOCIDO").mean() * 100.0), 2),
    }

    X_train, X_val, y_train, y_val, train_idx, val_idx, split_strategy = split_train_validation(
        X, y
    )
    train_start_date, train_end_date = _date_bounds(labeled.loc[train_idx])
    val_start_date, val_end_date = _date_bounds(labeled.loc[val_idx])

    logger.info(
        "Training on %s rows (%s -> %s), validating on %s rows (%s -> %s), split=%s, classes=%s",
        len(X_train),
        train_start_date,
        train_end_date,
        len(X_val),
        val_start_date,
        val_end_date,
        split_strategy,
        sorted(y.unique().tolist()),
    )

    if use_mlflow:
        _configure_mlflow_env(settings)

    candidates = build_candidate_models()
    results: list[TrainingCandidateResult] = []

    for candidate_name, estimator in candidates.items():
        cv_metrics = compute_walk_forward_cv(X, y, estimator=estimator, n_splits=4)

        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", clone(estimator)),
            ]
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_val)
        classes = list(pipe.classes_)
        y_proba = pipe.predict_proba(X_val) if hasattr(pipe, "predict_proba") else None

        metrics = {
            **compute_classification_metrics(y_val, y_pred, y_proba=y_proba, classes=classes),
            **cv_metrics,
            **coverage_metrics,
        }
        summary = build_evaluation_summary(y_val, y_pred, classes=classes)
        perm_importances = compute_semantic_permutation_importances(pipe, X_val, y_val)

        run_id: str | None = None
        if use_mlflow:
            with mlflow.start_run(run_name=candidate_name) as run:
                run_id = run.info.run_id
                mlflow.log_params(
                    {
                        "candidate_model": candidate_name,
                        "feature_set_version": feature_set_version,
                        "split_strategy": split_strategy,
                        "n_train": len(X_train),
                        "n_val": len(X_val),
                        "n_features": X.shape[1],
                        "classes": ",".join(classes),
                        "train_start_date": train_start_date or "unknown",
                        "train_end_date": train_end_date or "unknown",
                        "val_start_date": val_start_date or "unknown",
                        "val_end_date": val_end_date or "unknown",
                        "evaluation_mode": "3_rule_zero_leakage_policy",
                    }
                )
                mlflow.log_metrics(metrics)

                with tempfile.TemporaryDirectory() as tmpdir:
                    summary_path = Path(tmpdir) / "evaluation_summary.json"
                    summary_path.write_text(
                        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
                    )
                    mlflow.log_artifact(str(summary_path), artifact_path="evaluation")

                    perm_path = Path(tmpdir) / "permutation_importances.json"
                    perm_path.write_text(
                        json.dumps(perm_importances, indent=2, ensure_ascii=False),
                        encoding="utf-8",
                    )
                    mlflow.log_artifact(str(perm_path), artifact_path="evaluation")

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
                permutation_importances=perm_importances,
                run_id=run_id,
            )
        )

    best = max(
        results,
        key=lambda r: r.metrics.get("cv_f1_macro_mean", r.metrics["f1_macro"]),
    )
    promoted = False
    registered_version: str | None = None
    promotion_strategy = "offline_no_mlflow"
    promotion_reason = "MLflow disabled."
    champ_info: dict[str, Any] = {}

    if use_mlflow and best.run_id is not None:
        client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
        champ_info = _inspect_current_champion(
            client=client,
            settings=settings,
            val_labeled_df=labeled.loc[val_idx],
            X_val=X_val,
            y_val=y_val,
            candidate_pipeline=best.pipeline,
        )

        model_uri = f"runs:/{best.run_id}/model"
        mv = mlflow.register_model(model_uri=model_uri, name=settings.mlflow_model_name)
        registered_version = str(mv.version)

        decision = decide_champion_promotion(
            candidate_holdout_f1=best.metrics["f1_macro"],
            candidate_holdout_bal_acc=best.metrics["balanced_accuracy"],
            candidate_cv_f1=best.metrics.get("cv_f1_macro_mean"),
            has_existing_champion=bool(champ_info.get("has_existing_champion", False)),
            champion_clean_future_f1=champ_info.get("champion_clean_future_f1"),
            candidate_clean_future_f1=champ_info.get("candidate_clean_future_f1"),
            champion_cv_f1=champ_info.get("champion_cv_f1"),
            champion_legacy_holdout_f1=champ_info.get("champion_legacy_holdout_f1"),
            min_improvement=min_improvement,
        )
        promoted = decision.promote
        promotion_strategy = decision.strategy
        promotion_reason = decision.reason

        if (
            not promoted
            and allow_schema_upgrade
            and decision.strategy != "quality_floor"
            and champ_info.get("champion_feature_set_version") != feature_set_version
        ):
            promoted = True
            promotion_strategy = "schema_upgrade"
            promotion_reason = (
                f"Intentional schema upgrade from "
                f"{champ_info.get('champion_feature_set_version')} "
                f"to {feature_set_version} passing quality floor."
            )

        if promoted:
            client.set_registered_model_alias(
                name=settings.mlflow_model_name,
                alias=settings.mlflow_model_alias,
                version=registered_version,
            )
            logger.info(
                "PROMOTED %s v%s (%s) to @%s [%s]: %s",
                settings.mlflow_model_name,
                registered_version,
                best.model_name,
                settings.mlflow_model_alias,
                promotion_strategy,
                promotion_reason,
            )
        else:
            logger.info(
                "NOT PROMOTED %s v%s (%s) [%s]: %s",
                settings.mlflow_model_name,
                registered_version,
                best.model_name,
                promotion_strategy,
                promotion_reason,
            )

    return {
        "best_model": best.model_name,
        "feature_set_version": feature_set_version,
        "coverage_metrics": coverage_metrics,
        "best_metrics": best.metrics,
        "best_run_id": best.run_id,
        "registered_version": registered_version,
        "promoted_to_champion": promoted,
        "promotion_strategy": promotion_strategy,
        "promotion_reason": promotion_reason,
        "train_date_range": [train_start_date, train_end_date],
        "val_date_range": [val_start_date, val_end_date],
        "previous_champion": champ_info,
        "all_candidates": {r.model_name: r.metrics for r in results},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Euskadi traffic severity models.")
    parser.add_argument("--lookback-days", type=int, default=45)
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--min-improvement", type=float, default=0.0)
    parser.add_argument("--allow-schema-upgrade", action="store_true")
    args = parser.parse_args()

    df = TrafficDataLoader().load_enriched_labeled_dataframe(lookback_days=args.lookback_days)
    outcome = train_and_register(
        df,
        use_mlflow=not args.no_mlflow,
        min_improvement=args.min_improvement,
        allow_schema_upgrade=args.allow_schema_upgrade,
    )
    print(json.dumps(outcome, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
