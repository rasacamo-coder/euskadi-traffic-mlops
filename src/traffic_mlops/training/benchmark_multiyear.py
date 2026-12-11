"""Multi-year (45d vs 1y vs 3y) benchmark over unplanned Euskadi traffic incidences."""

from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import Pipeline

from traffic_mlops.config import get_settings
from traffic_mlops.features.preprocessing import build_preprocessor, extract_features
from traffic_mlops.ingestion.loader import TrafficDataLoader
from traffic_mlops.training.evaluate import compute_classification_metrics

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")

BENCHMARK_EXPERIMENT = "euskadi-traffic-unplanned-multiyear"
HOLDOUT_CUTOFF_DATE = date(2026, 10, 27)
OUTPUT_JSON_PATH = Path("docs/benchmark_multiyear_unplanned.json")


def _compute_decay_weights(
    raw_dates: pd.Series, ref_date: date, half_life_days: float
) -> np.ndarray:
    parsed = pd.to_datetime(raw_dates, errors="coerce").dt.date
    ages = np.array(
        [max(0, (ref_date - d).days) if pd.notna(d) else 365 for d in parsed],
        dtype=float,
    )
    return np.exp(-np.log(2.0) * ages / max(half_life_days, 1.0))


def _compute_brier_and_calibration(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    classes: list[str],
) -> dict[str, float]:
    out: dict[str, float] = {}
    out["log_loss"] = float(log_loss(y_true, y_proba, labels=classes))
    if len(classes) == 2:
        y_bin = (y_true == classes[1]).astype(int)
        out["brier_score"] = float(brier_score_loss(y_bin, y_proba[:, 1]))
    else:
        briers = [
            brier_score_loss((y_true == cls).astype(int), y_proba[:, idx])
            for idx, cls in enumerate(classes)
        ]
        out["brier_score"] = float(np.mean(briers))
    max_conf = np.max(y_proba, axis=1)
    out["pct_conf_ge_99"] = round(float(np.mean(max_conf >= 0.99) * 100.0), 2)
    out["mean_confidence"] = round(float(np.mean(max_conf)), 4)
    return out


def _build_base_classifier(algo: str, random_state: int = 42) -> Any:
    if algo == "random_forest":
        return RandomForestClassifier(
            n_estimators=220,
            max_depth=16,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        )
    return HistGradientBoostingClassifier(
        max_iter=220,
        max_depth=8,
        learning_rate=0.07,
        class_weight="balanced",
        random_state=random_state,
    )


def _run_one_experiment(
    task: str,
    window_label: str,
    algo: str,
    half_life_days: float | None,
    calibrated: bool,
    df_train_raw: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    classes: list[str],
    use_mlflow: bool = True,
) -> dict[str, Any]:
    X_train = extract_features(df_train_raw)
    y_train = (
        df_train_raw["severity_label"]
        if task == "multiclass"
        else np.where(df_train_raw["severity_label"] == "BAJA", "BAJA", "COMPLICADA")
    )
    y_train_s = pd.Series(y_train, index=df_train_raw.index).astype(str)

    base_clf = _build_base_classifier(algo)
    if calibrated:
        step_name = "cal"
        clf_step: Any = CalibratedClassifierCV(estimator=base_clf, method="sigmoid", cv=3)
    else:
        step_name = "classifier"
        clf_step = base_clf

    pipe = Pipeline([("preprocessor", build_preprocessor()), (step_name, clf_step)])

    fit_params: dict[str, Any] = {}
    if half_life_days is not None:
        cutoff_train_end = pd.to_datetime(df_train_raw["raw_date"]).dt.date.max()
        weights = _compute_decay_weights(
            df_train_raw["raw_date"],
            ref_date=cutoff_train_end,
            half_life_days=half_life_days,
        )
        fit_params[f"{step_name}__sample_weight"] = weights

    pipe.fit(X_train, y_train_s, **fit_params)

    y_pred = np.asarray(pipe.predict(X_test), dtype=str)
    y_proba = np.asarray(pipe.predict_proba(X_test), dtype=float)
    pipe_classes = [str(c) for c in pipe.classes_]
    col_order = [pipe_classes.index(c) for c in classes]
    y_proba_ordered = y_proba[:, col_order]
    y_true_arr = np.asarray(y_test, dtype=str)

    metrics = compute_classification_metrics(
        y_true=y_true_arr,
        y_pred=y_pred,
        y_proba=y_proba_ordered,
        classes=classes,
    )
    metrics.update(_compute_brier_and_calibration(y_true_arr, y_proba_ordered, classes))

    # Strict generalization on roads unseen or rare (<5 occurrences) during training
    road_counts = X_train["road_clean"].value_counts()
    rare_mask = X_test["road_clean"].map(lambda r: road_counts.get(r, 0) < 5).to_numpy()
    if np.any(rare_mask):
        rare_metrics = compute_classification_metrics(
            y_true=y_true_arr[rare_mask],
            y_pred=y_pred[rare_mask],
            classes=classes,
        )
        metrics["unseen_road_n"] = int(np.sum(rare_mask))
        metrics["unseen_road_acc"] = round(float(rare_metrics["accuracy"]), 4)
        metrics["unseen_road_f1_macro"] = round(float(rare_metrics["f1_macro"]), 4)

    if task == "multiclass":
        alta_mask = y_true_arr == "ALTA"
        metrics["alta_support"] = int(np.sum(alta_mask))
        metrics["alta_recall"] = (
            round(float(np.mean(y_pred[alta_mask] == "ALTA")), 4) if np.any(alta_mask) else 0.0
        )

    metrics["train_rows"] = int(len(df_train_raw))
    metrics["test_rows"] = int(len(X_test))

    run_name = f"{task}__{window_label}__{algo}"
    if half_life_days is not None:
        run_name += f"__decay{int(half_life_days)}"
    if calibrated:
        run_name += "__calibrated"

    if use_mlflow:
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params(
                {
                    "task": task,
                    "window": window_label,
                    "algorithm": algo,
                    "half_life_days": str(half_life_days or "none"),
                    "calibrated": str(calibrated),
                    "holdout_cutoff": HOLDOUT_CUTOFF_DATE.isoformat(),
                }
            )
            mlflow.log_metrics(
                {k: round(float(v), 5) for k, v in metrics.items() if isinstance(v, (int, float))}
            )

    result = {
        "run_name": run_name,
        "task": task,
        "window": window_label,
        "algorithm": algo,
        "half_life_days": half_life_days,
        "calibrated": calibrated,
        **{k: round(float(v), 4) if isinstance(v, float) else v for k, v in metrics.items()},
    }
    logger.info("Finished %s -> %s", run_name, result)
    return result


def run_benchmark(use_mlflow: bool = True) -> list[dict[str, Any]]:
    settings = get_settings()
    if use_mlflow:
        os.environ["MLFLOW_S3_ENDPOINT_URL"] = settings.minio_endpoint
        os.environ["AWS_ACCESS_KEY_ID"] = settings.aws_access_key_id
        os.environ["AWS_SECRET_ACCESS_KEY"] = settings.aws_secret_access_key
        os.environ["AWS_DEFAULT_REGION"] = settings.aws_default_region
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.set_experiment(BENCHMARK_EXPERIMENT)

    loader = TrafficDataLoader(settings)
    df = loader.load_enriched_labeled_dataframe(lookback_days=None, unplanned_only=True)
    if df.empty:
        raise RuntimeError("No labeled unplanned incidences found in PostgreSQL.")

    df["raw_date_d"] = pd.to_datetime(df["raw_date"], errors="coerce").dt.date
    test_df = df[df["raw_date_d"] >= HOLDOUT_CUTOFF_DATE].copy()
    train_pool = df[df["raw_date_d"] < HOLDOUT_CUTOFF_DATE].copy()
    if test_df.empty or train_pool.empty:
        raise RuntimeError("Insufficient rows before/after holdout cutoff.")

    X_test = extract_features(test_df)
    y_test_multi = test_df["severity_label"].astype(str)
    y_test_bin = pd.Series(
        np.where(test_df["severity_label"] == "BAJA", "BAJA", "COMPLICADA"),
        index=test_df.index,
    ).astype(str)

    w_45d = train_pool[train_pool["raw_date_d"] >= (HOLDOUT_CUTOFF_DATE - timedelta(days=45))]
    w_1y = train_pool[train_pool["raw_date_d"] >= (HOLDOUT_CUTOFF_DATE - timedelta(days=365))]
    w_3y = train_pool

    logger.info(
        "Unplanned benchmark windows -> 45d=%s, 1y=%s, 3y=%s | strict future test(>=%s)=%s",
        len(w_45d),
        len(w_1y),
        len(w_3y),
        HOLDOUT_CUTOFF_DATE,
        len(test_df),
    )

    configs: list[tuple[str, str, pd.DataFrame, str, float | None, bool]] = [
        # Task A: 3 classes (BAJA / MEDIA / ALTA)
        ("multiclass", "45d", w_45d, "hist_gradient_boosting", None, False),
        ("multiclass", "45d", w_45d, "random_forest", None, False),
        ("multiclass", "1y", w_1y, "hist_gradient_boosting", None, False),
        ("multiclass", "1y", w_1y, "random_forest", None, False),
        ("multiclass", "3y", w_3y, "hist_gradient_boosting", None, False),
        ("multiclass", "3y", w_3y, "random_forest", None, False),
        ("multiclass", "3y", w_3y, "hist_gradient_boosting", 365.0, False),
        ("multiclass", "3y", w_3y, "hist_gradient_boosting", 365.0, True),
        # Task B: Binary operational risk (BAJA vs COMPLICADA [MEDIA/ALTA])
        ("binary_risk", "45d", w_45d, "hist_gradient_boosting", None, False),
        ("binary_risk", "1y", w_1y, "hist_gradient_boosting", None, False),
        ("binary_risk", "3y", w_3y, "hist_gradient_boosting", None, False),
        ("binary_risk", "3y", w_3y, "hist_gradient_boosting", 365.0, False),
        ("binary_risk", "3y", w_3y, "hist_gradient_boosting", 365.0, True),
        ("binary_risk", "3y", w_3y, "random_forest", 365.0, True),
    ]

    results: list[dict[str, Any]] = []
    for task, w_lbl, w_df, algo, half_life, cal in configs:
        y_t = y_test_multi if task == "multiclass" else y_test_bin
        classes = ["ALTA", "BAJA", "MEDIA"] if task == "multiclass" else ["BAJA", "COMPLICADA"]
        results.append(
            _run_one_experiment(
                task=task,
                window_label=w_lbl,
                algo=algo,
                half_life_days=half_life,
                calibrated=cal,
                df_train_raw=w_df,
                X_test=X_test,
                y_test=y_t,
                classes=classes,
                use_mlflow=use_mlflow,
            )
        )

    OUTPUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("Saved benchmark summary to %s", OUTPUT_JSON_PATH)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run 45d vs 1y vs 3y unplanned incidents benchmark."
    )
    parser.add_argument("--no-mlflow", action="store_true", help="Skip MLflow logging.")
    args = parser.parse_args()
    results = run_benchmark(use_mlflow=not args.no_mlflow)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
