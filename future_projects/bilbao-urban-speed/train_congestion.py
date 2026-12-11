"""Training pipeline for road speed & congestion prediction from flow meters + weather."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models.signature import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from traffic_mlops.config import Settings, get_settings
from traffic_mlops.ingestion.enrichment_loader import EnrichmentLoader

logger = logging.getLogger(__name__)

CONGESTION_CAT_FEATURES = ["meter_id"]
CONGESTION_NUM_FEATURES = [
    "hour",
    "slot_start_min",
    "day_of_week",
    "is_weekend",
    "sin_hour",
    "cos_hour",
    "temp_c",
    "precip_mm",
    "precip_3h_mm",
    "wind_gust_kmh",
    "meter_free_flow_kmh",
]
CONGESTION_ALL_FEATURES = CONGESTION_CAT_FEATURES + CONGESTION_NUM_FEATURES


def classify_congestion_level(
    predicted_speed_kmh: float,
    free_flow_speed_kmh: float,
) -> tuple[float, str]:
    """Map predicted speed vs free-flow p90 speed into congestion index [0,1] and level."""
    ref_speed = max(float(free_flow_speed_kmh), 5.0)
    ratio = float(np.clip(float(predicted_speed_kmh) / ref_speed, 0.0, 1.2))
    congestion_index = round(float(np.clip(1.0 - ratio, 0.0, 1.0)), 3)
    if ratio >= 0.70:
        level = "FLUIDO"
    elif ratio >= 0.40:
        level = "MODERADO"
    else:
        level = "CONGESTIONADO"
    return congestion_index, level


def extract_congestion_features(
    df: pd.DataFrame,
    free_flow_map: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Build engineered features for speed/congestion regression without leaking target."""
    if df.empty:
        return pd.DataFrame(columns=CONGESTION_ALL_FEATURES)

    out = pd.DataFrame(index=df.index)
    out["meter_id"] = df["meter_id"].astype(str)

    if "slot_start_min" in df.columns and df["slot_start_min"].notna().any():
        slot_min = pd.to_numeric(df["slot_start_min"], errors="coerce").fillna(720.0)
    else:
        hour_fallback = pd.to_numeric(df.get("hour", 12), errors="coerce").fillna(12.0)
        slot_min = hour_fallback * 60.0

    hour_val = (
        pd.to_numeric(df["hour"], errors="coerce").fillna(slot_min // 60.0)
        if "hour" in df.columns
        else (slot_min // 60.0)
    )
    out["hour"] = np.clip(hour_val.astype(float), 0.0, 23.0)
    out["slot_start_min"] = np.clip(slot_min.astype(float), 0.0, 1439.0)

    if "flow_date" in df.columns:
        dt = pd.to_datetime(df["flow_date"], errors="coerce")
        dow = dt.dt.dayofweek.fillna(0.0).astype(float)
    else:
        dow = pd.to_numeric(df.get("day_of_week", 0), errors="coerce").fillna(0.0).astype(float)

    out["day_of_week"] = dow
    out["is_weekend"] = (dow >= 5).astype(float)

    angle = 2.0 * math.pi * (out["slot_start_min"] / 1440.0)
    out["sin_hour"] = np.sin(angle).astype(float)
    out["cos_hour"] = np.cos(angle).astype(float)

    for col in ("temp_c", "precip_mm", "precip_3h_mm", "wind_gust_kmh"):
        if col in df.columns:
            out[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
        else:
            out[col] = np.nan

    fmap = free_flow_map or {}
    default_ff = float(np.median(list(fmap.values()))) if fmap else 30.0
    out["meter_free_flow_kmh"] = (
        out["meter_id"].map(lambda m: float(fmap.get(m, default_ff))).astype(float)
    )
    return out[CONGESTION_ALL_FEATURES]


def build_congestion_preprocessor() -> ColumnTransformer:
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="DESCONOCIDO")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("cat", cat_pipe, CONGESTION_CAT_FEATURES),
            ("num", num_pipe, CONGESTION_NUM_FEATURES),
        ],
        remainder="drop",
    )


def _build_meter_profiles(train_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    profiles: dict[str, dict[str, Any]] = {}
    for mid, grp in train_df.groupby("meter_id"):
        speeds = pd.to_numeric(grp["speed_avg"], errors="coerce").dropna()
        if speeds.empty:
            continue
        first = grp.iloc[0]
        profiles[str(mid)] = {
            "meter_id": str(mid),
            "province": str(first.get("province") or "BIZKAIA"),
            "description": str(first.get("description") or mid),
            "latitude": float(first["latitude"]) if pd.notna(first.get("latitude")) else None,
            "longitude": float(first["longitude"]) if pd.notna(first.get("longitude")) else None,
            "free_flow_speed_kmh": round(float(np.percentile(speeds, 90)), 2),
            "mean_speed_kmh": round(float(speeds.mean()), 2),
            "readings": int(len(speeds)),
        }
    return profiles


def _compute_regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae_kmh": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse_kmh": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def _configure_congestion_mlflow(settings: Settings) -> None:
    os.environ["MLFLOW_S3_ENDPOINT_URL"] = settings.minio_endpoint
    os.environ["AWS_ACCESS_KEY_ID"] = settings.aws_access_key_id
    os.environ["AWS_SECRET_ACCESS_KEY"] = settings.aws_secret_access_key
    os.environ["AWS_DEFAULT_REGION"] = settings.aws_default_region
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_congestion_model_name)


def train_congestion_model(
    df: pd.DataFrame,
    settings: Settings | None = None,
    use_mlflow: bool = True,
    min_r2_floor: float = 0.15,
) -> dict[str, Any]:
    """Train regressors for speed_avg prediction, evaluate via Walk-Forward CV, register best."""
    cfg = settings or get_settings()
    clean_df = df.dropna(subset=["meter_id", "speed_avg"]).copy()
    clean_df["speed_avg"] = pd.to_numeric(clean_df["speed_avg"], errors="coerce")
    clean_df = clean_df[clean_df["speed_avg"] > 0].copy()

    sort_cols = [c for c in ("flow_date", "slot_start_min", "meter_id") if c in clean_df.columns]
    if sort_cols:
        clean_df = clean_df.sort_values(sort_cols).reset_index(drop=True)

    if len(clean_df) < 100:
        raise ValueError(f"Not enough speed readings to train congestion model: {len(clean_df)}")

    split_pos = int(len(clean_df) * 0.8)
    train_df = clean_df.iloc[:split_pos].copy()
    val_df = clean_df.iloc[split_pos:].copy()

    meter_profiles = _build_meter_profiles(train_df)
    free_flow_map = {k: float(v["free_flow_speed_kmh"]) for k, v in meter_profiles.items()}

    X_train = extract_congestion_features(train_df, free_flow_map=free_flow_map)
    y_train = train_df["speed_avg"].astype(float)
    X_val = extract_congestion_features(val_df, free_flow_map=free_flow_map)
    y_val = val_df["speed_avg"].astype(float)
    X_all = extract_congestion_features(clean_df, free_flow_map=free_flow_map)
    y_all = clean_df["speed_avg"].astype(float)

    candidates = {
        "ridge": Ridge(alpha=1.0),
        "random_forest_regressor": RandomForestRegressor(
            n_estimators=180,
            max_depth=16,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1,
        ),
        "hist_gradient_boosting_regressor": HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=0.06,
            max_depth=8,
            random_state=42,
        ),
    }

    if use_mlflow:
        _configure_congestion_mlflow(cfg)

    results: dict[str, dict[str, Any]] = {}
    tscv = TimeSeriesSplit(n_splits=4)

    for algo_name, est in candidates.items():
        cv_maes: list[float] = []
        cv_r2s: list[float] = []
        for tr_idx, va_idx in tscv.split(X_all):
            fold_pipe = Pipeline(
                steps=[
                    ("preprocessor", build_congestion_preprocessor()),
                    ("regressor", clone(est)),
                ]
            )
            fold_pipe.fit(X_all.iloc[tr_idx], y_all.iloc[tr_idx])
            fold_preds = fold_pipe.predict(X_all.iloc[va_idx])
            fold_m = _compute_regression_metrics(y_all.iloc[va_idx], fold_preds)
            cv_maes.append(fold_m["mae_kmh"])
            cv_r2s.append(fold_m["r2"])

        pipe = Pipeline(
            steps=[
                ("preprocessor", build_congestion_preprocessor()),
                ("regressor", clone(est)),
            ]
        )
        pipe.fit(X_train, y_train)
        val_preds = pipe.predict(X_val)
        holdout_m = _compute_regression_metrics(y_val, val_preds)
        metrics = {
            **holdout_m,
            "cv_mae_kmh_mean": round(float(np.mean(cv_maes)), 4),
            "cv_r2_mean": round(float(np.mean(cv_r2s)), 4),
        }

        run_id: str | None = None
        if use_mlflow:
            with mlflow.start_run(run_name=algo_name) as run:
                run_id = run.info.run_id
                mlflow.log_params(
                    {
                        "algorithm": algo_name,
                        "total_rows": len(clean_df),
                        "train_rows": len(train_df),
                        "val_rows": len(val_df),
                        "active_meters": len(meter_profiles),
                    }
                )
                mlflow.log_metrics(metrics)
                sig = infer_signature(X_train, pipe.predict(X_train))
                mlflow.sklearn.log_model(pipe, artifact_path="model", signature=sig)
                with tempfile.TemporaryDirectory() as tmpdir:
                    prof_path = Path(tmpdir) / "meter_profiles.json"
                    prof_path.write_text(json.dumps(meter_profiles, indent=2), encoding="utf-8")
                    mlflow.log_artifact(str(prof_path))

        results[algo_name] = {"pipeline": pipe, "metrics": metrics, "run_id": run_id}
        logger.info("Congestion candidate %s -> %s", algo_name, metrics)

    # Best model minimizes CV MAE (tie-breaker: highest R²)
    best_name = min(
        results.keys(),
        key=lambda k: (results[k]["metrics"]["cv_mae_kmh_mean"], -results[k]["metrics"]["r2"]),
    )
    best = results[best_name]
    best_metrics = best["metrics"]

    promoted = False
    registered_version: str | None = None
    promotion_reason = "Offline run (MLflow disabled)."

    if use_mlflow and best["run_id"]:
        client = MlflowClient(tracking_uri=cfg.mlflow_tracking_uri)
        model_name = cfg.mlflow_congestion_model_name
        alias = cfg.mlflow_model_alias
        try:
            client.get_registered_model(model_name)
        except Exception:
            client.create_registered_model(model_name)

        mv = client.create_model_version(
            name=model_name,
            source=f"runs:/{best['run_id']}/model",
            run_id=best["run_id"],
        )
        registered_version = str(mv.version)

        prev_cv_mae: float | None = None
        try:
            prev_mv = client.get_model_version_by_alias(model_name, alias)
            prev_run = client.get_run(prev_mv.run_id)
            if "cv_mae_kmh_mean" in prev_run.data.metrics:
                prev_cv_mae = float(prev_run.data.metrics["cv_mae_kmh_mean"])
        except Exception:
            prev_cv_mae = None

        if best_metrics["r2"] < min_r2_floor:
            promotion_reason = (
                f"Rejected: holdout R2={best_metrics['r2']:.4f} below floor {min_r2_floor:.2f}."
            )
        elif prev_cv_mae is None:
            promoted = True
            promotion_reason = (
                f"Promoted first @{alias} congestion model (R2={best_metrics['r2']:.4f})."
            )
        elif best_metrics["cv_mae_kmh_mean"] <= prev_cv_mae:
            promoted = True
            promotion_reason = (
                f"Promoted: cv_mae={best_metrics['cv_mae_kmh_mean']:.3f} <= prev={prev_cv_mae:.3f}."
            )
        else:
            promotion_reason = (
                f"Kept existing @{alias}: cv_mae={best_metrics['cv_mae_kmh_mean']:.3f} > "
                f"prev={prev_cv_mae:.3f}."
            )

        if promoted:
            client.set_registered_model_alias(model_name, alias, mv.version)

    return {
        "best_model": best_name,
        "best_metrics": best_metrics,
        "best_run_id": best["run_id"],
        "registered_version": registered_version,
        "promoted_to_champion": promoted,
        "promotion_reason": promotion_reason,
        "active_meters": len(meter_profiles),
        "total_rows": len(clean_df),
        "meter_profiles": meter_profiles,
        "all_candidates": {k: v["metrics"] for k, v in results.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Euskadi traffic congestion regressor.")
    parser.add_argument("--lookback-days", type=int, default=45)
    parser.add_argument("--backfill-days", type=int, default=0)
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s"
    )
    loader = EnrichmentLoader()
    if args.backfill_days > 0:
        loader.backfill_active_flows(days=args.backfill_days)
    df = loader.load_flows_training_dataframe(lookback_days=args.lookback_days)
    outcome = train_congestion_model(df, use_mlflow=not args.no_mlflow)
    outcome_printable = {k: v for k, v in outcome.items() if k != "meter_profiles"}
    print(json.dumps(outcome_printable, indent=2))


if __name__ == "__main__":
    main()
