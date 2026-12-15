"""Evidently data drift detection persisted to MinIO (HTML) and PostgreSQL (Grafana metrics)."""

from __future__ import annotations

import argparse
import json
import logging
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import boto3
import numpy as np
import pandas as pd
from botocore.exceptions import ClientError
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report
from scipy.spatial.distance import jensenshannon
from sqlalchemy import create_engine, text

from traffic_mlops.config import Settings, get_settings
from traffic_mlops.features.preprocessing import ALL_MODEL_FEATURES, extract_features
from traffic_mlops.ingestion.loader import TrafficDataLoader

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")

MONITORED_COLUMNS = [
    "incidence_type",
    "cause",
    "province",
    "road_clean",
    "time_slot",
    "latitude",
    "longitude",
    "pk_start",
    "segment_length_km",
    "hour",
    "day_of_week",
    "is_weekend",
    "temp_c",
    "precip_mm",
    "wind_gust_kmh",
    "osm_highway",
    "osm_lanes",
    "osm_maxspeed",
]


def apply_synthetic_drift(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Inject realistic traffic distribution shift for live MLOps drift demonstrations."""
    rng = np.random.default_rng(seed)
    drifted = df.copy()
    if "province" in drifted.columns:
        drifted["province"] = "ARABA"
    if "incidence_type" in drifted.columns:
        drifted["incidence_type"] = "Meteorológica"
    if "cause" in drifted.columns:
        drifted["cause"] = "Nieve / Hielo"
    if "hour" in drifted.columns:
        drifted["hour"] = rng.integers(0, 5, size=len(drifted))
    if "time_slot" in drifted.columns:
        drifted["time_slot"] = "madrugada"
    if "segment_length_km" in drifted.columns:
        drifted["segment_length_km"] = pd.to_numeric(
            drifted["segment_length_km"], errors="coerce"
        ).fillna(0.0) + rng.uniform(12.0, 35.0, size=len(drifted))
    if "pk_start" in drifted.columns:
        drifted["pk_start"] = (
            pd.to_numeric(drifted["pk_start"], errors="coerce").fillna(10.0) + 120.0
        )
    return drifted


def compute_drift_report(
    reference_features: pd.DataFrame,
    current_features: pd.DataFrame,
    columns: list[str] | None = None,
) -> tuple[dict[str, Any], Report]:
    """Run Evidently DataDriftPreset and extract structured summary & column-level metrics."""
    cols = [
        c
        for c in (columns or MONITORED_COLUMNS)
        if c in reference_features.columns and c in current_features.columns
    ]
    if not cols:
        cols = [c for c in ALL_MODEL_FEATURES if c in reference_features.columns]

    ref = reference_features[cols].copy()
    cur = current_features[cols].copy()

    # Drop columns that are completely null in either split so statistical tests never fail
    usable_cols = [c for c in cols if ref[c].notna().any() and cur[c].notna().any()]
    ref = ref[usable_cols]
    cur = cur[usable_cols]

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=ref, current_data=cur)
    report_dict = report.as_dict()

    dataset_drift = False
    drift_share = 0.0
    n_drifted = 0
    n_total = len(usable_cols)
    column_metrics: list[dict[str, Any]] = []

    for metric in report_dict.get("metrics", []):
        metric_id = metric.get("metric")
        result = metric.get("result", {})
        if metric_id == "DatasetDriftMetric":
            dataset_drift = bool(result.get("dataset_drift", False))
            drift_share = float(result.get("share_of_drifted_columns", 0.0))
            n_drifted = int(result.get("number_of_drifted_columns", 0))
            n_total = int(result.get("number_of_columns", n_total))
        elif metric_id == "DataDriftTable":
            drift_by_col = result.get("drift_by_columns", {})
            for col_name, info in drift_by_col.items():
                column_metrics.append(
                    {
                        "column_name": str(col_name),
                        "column_type": str(info.get("column_type", "unknown")),
                        "stattest_name": str(info.get("stattest_name", "unknown")),
                        "drift_score": float(info.get("drift_score", 0.0)),
                        "drift_detected": bool(info.get("drift_detected", False)),
                    }
                )

    summary = {
        "n_reference": int(len(ref)),
        "n_current": int(len(cur)),
        "dataset_drift": dataset_drift,
        "drift_share": round(drift_share, 4),
        "n_drifted_columns": n_drifted,
        "n_total_columns": n_total,
        "columns": column_metrics,
    }
    return summary, report


def _upload_html_report(report: Report, settings: Settings, run_ts: datetime) -> str:
    s3 = boto3.client(
        "s3",
        endpoint_url=settings.minio_endpoint,
        aws_access_key_id=settings.aws_access_key_id,
        aws_secret_access_key=settings.aws_secret_access_key,
        region_name=settings.aws_default_region,
    )
    bucket = settings.minio_bucket_evidently
    try:
        s3.head_bucket(Bucket=bucket)
    except ClientError:
        s3.create_bucket(Bucket=bucket)

    key = f"drift_report_{run_ts.strftime('%Y%m%d_%H%M%S')}.html"
    with tempfile.TemporaryDirectory() as tmpdir:
        html_path = Path(tmpdir) / key
        report.save_html(str(html_path))
        s3.put_object(
            Bucket=bucket,
            Key=key,
            Body=html_path.read_bytes(),
            ContentType="text/html",
        )
    return f"s3://{bucket}/{key}"


def _compute_prediction_drift(
    ref_labels: pd.Series,
    loader: TrafficDataLoader,
    current_days: int,
) -> float | None:
    """Measure Jensen-Shannon distance between reference labels and live serving predictions."""
    clean_ref = ref_labels.dropna().astype(str)
    if len(clean_ref) < 10:
        return None

    try:
        since_ts = datetime.now(UTC) - timedelta(days=int(current_days))
        with loader.engine.connect() as conn:
            rows = (
                conn.execute(
                    text(
                        """
                        SELECT predicted_class
                        FROM monitoring.prediction_logs
                        WHERE predicted_at >= :since_ts
                          AND predicted_class IS NOT NULL
                          AND COALESCE(incidence_type, '') NOT IN (
                              'Puertos de montaña',
                              'Vialidad invernal tramos'
                          )
                        """
                    ),
                    {"since_ts": since_ts},
                )
                .scalars()
                .all()
            )
    except Exception as exc:
        logger.warning("Skipping prediction_drift computation: %s", exc)
        return None

    if len(rows) < 10:
        return None

    live_series = pd.Series([str(r) for r in rows])
    classes = sorted(set(clean_ref.unique()).union(set(live_series.unique())))
    ref_dist = clean_ref.value_counts(normalize=True).reindex(classes, fill_value=0.0).to_numpy()
    live_dist = live_series.value_counts(normalize=True).reindex(classes, fill_value=0.0).to_numpy()

    js_dist = float(jensenshannon(ref_dist, live_dist, base=2))
    if np.isnan(js_dist):
        return 0.0
    return round(js_dist, 4)


def _persist_metrics_to_postgres(
    summary: dict[str, Any],
    reference_window: str,
    current_window: str,
    report_s3_uri: str | None,
    settings: Settings,
) -> int:
    engine = create_engine(settings.dw_sqlalchemy_url, pool_pre_ping=True)
    try:
        with engine.begin() as conn:
            drift_run_id = conn.execute(
                text(
                    """
                    INSERT INTO monitoring.drift_metrics (
                        reference_window, current_window, n_reference, n_current,
                        dataset_drift, drift_share, n_drifted_columns, n_total_columns,
                        prediction_drift, report_s3_uri
                    ) VALUES (
                        :reference_window, :current_window, :n_reference, :n_current,
                        :dataset_drift, :drift_share, :n_drifted_columns, :n_total_columns,
                        :prediction_drift, :report_s3_uri
                    )
                    RETURNING id
                    """
                ),
                {
                    "reference_window": reference_window,
                    "current_window": current_window,
                    "n_reference": summary["n_reference"],
                    "n_current": summary["n_current"],
                    "dataset_drift": summary["dataset_drift"],
                    "drift_share": summary["drift_share"],
                    "n_drifted_columns": summary["n_drifted_columns"],
                    "n_total_columns": summary["n_total_columns"],
                    "prediction_drift": summary.get("prediction_drift"),
                    "report_s3_uri": report_s3_uri,
                },
            ).scalar_one()

            if summary["columns"]:
                col_rows = [
                    {
                        "drift_run_id": int(drift_run_id),
                        **col,
                    }
                    for col in summary["columns"]
                ]
                conn.execute(
                    text(
                        """
                        INSERT INTO monitoring.column_drift_metrics (
                            drift_run_id, column_name, column_type,
                            stattest_name, drift_score, drift_detected
                        ) VALUES (
                            :drift_run_id, :column_name, :column_type,
                            :stattest_name, :drift_score, :drift_detected
                        )
                        """
                    ),
                    col_rows,
                )

        return int(drift_run_id)
    finally:
        engine.dispose()


def run_drift_monitoring(
    reference_days: int = 45,
    current_days: int = 7,
    simulate_drift: bool = False,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Compare reference historical traffic features vs recent window and store results."""
    settings = settings or get_settings()
    loader = TrafficDataLoader(settings=settings)
    try:
        df = loader.load_enriched_labeled_dataframe(lookback_days=reference_days + current_days)

        if len(df) < 40:
            raise ValueError(
                f"Not enough warehouse rows for drift monitoring (found {len(df)}, need >= 40)."
            )

        features = extract_features(df)
        raw_dates = (
            pd.to_datetime(df["raw_date"], errors="coerce")
            if "raw_date" in df.columns
            else pd.Series(pd.NaT, index=df.index)
        )
        valid_dates = raw_dates.dropna()

        used_date_split = False
        if not valid_dates.empty:
            cutoff = valid_dates.max() - pd.Timedelta(days=int(current_days))
            cur_mask = raw_dates > cutoff
            ref_mask = raw_dates <= cutoff
            if int(cur_mask.sum()) >= 15 and int(ref_mask.sum()) >= 15:
                ref_df = features.loc[ref_mask].reset_index(drop=True)
                cur_df = features.loc[cur_mask].reset_index(drop=True)
                ref_labels = (
                    df.loc[ref_mask, "severity_label"]
                    if "severity_label" in df.columns
                    else pd.Series(dtype=str)
                )
                used_date_split = True

        if not used_date_split:
            split_idx = int(len(features) * 0.75)
            ref_df = features.iloc[:split_idx].reset_index(drop=True)
            cur_df = features.iloc[split_idx:].reset_index(drop=True)
            ref_labels = (
                df.iloc[:split_idx]["severity_label"]
                if "severity_label" in df.columns
                else pd.Series(dtype=str)
            )

        current_label = (
            f"last_{current_days}d_simulated_drift" if simulate_drift else f"last_{current_days}d"
        )
        if simulate_drift:
            cur_df = apply_synthetic_drift(cur_df)

        summary, report = compute_drift_report(ref_df, cur_df)
        summary["prediction_drift"] = _compute_prediction_drift(
            ref_labels=ref_labels,
            loader=loader,
            current_days=current_days,
        )
        run_ts = datetime.now(UTC)

        report_s3_uri = _upload_html_report(report, settings, run_ts)
        drift_run_id = _persist_metrics_to_postgres(
            summary=summary,
            reference_window=f"prev_{reference_days}d",
            current_window=current_label,
            report_s3_uri=report_s3_uri,
            settings=settings,
        )

        result = {
            "drift_run_id": drift_run_id,
            "report_s3_uri": report_s3_uri,
            "simulate_drift": simulate_drift,
            **summary,
        }
        logger.info(
            "Drift monitoring complete: %s", {k: v for k, v in result.items() if k != "columns"}
        )
        return result
    finally:
        if loader._engine is not None:
            loader._engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Evidently drift monitoring.")
    parser.add_argument("--reference-days", type=int, default=45)
    parser.add_argument("--current-days", type=int, default=7)
    parser.add_argument("--simulate-drift", action="store_true")
    args = parser.parse_args()

    result = run_drift_monitoring(
        reference_days=args.reference_days,
        current_days=args.current_days,
        simulate_drift=args.simulate_drift,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
