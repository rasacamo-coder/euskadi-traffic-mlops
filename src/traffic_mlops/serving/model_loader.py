"""Model loading from MLflow Model Registry and prediction logging to PostgreSQL."""

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.metrics import f1_score
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from traffic_mlops.config import Settings, get_settings
from traffic_mlops.features.preprocessing import ALL_MODEL_FEATURES

logger = logging.getLogger(__name__)

SEMANTIC_FEATURE_GROUPS: list[tuple[str, list[str]]] = [
    ("Tipo de incidencia", ["incidence_type"]),
    ("Causa reportada", ["cause"]),
    ("Carretera", ["road_clean"]),
    ("Sentido", ["direction_clean"]),
    ("Provincia", ["province"]),
    ("Tramo / PK", ["pk_start", "pk_end", "segment_length_km"]),
    ("Ubicación GPS", ["latitude", "longitude", "has_valid_coords"]),
    ("Franja horaria", ["hour", "time_slot"]),
    (
        "Día / Estacionalidad",
        ["day_of_week", "month", "day_of_year_sin", "day_of_year_cos", "is_weekend"],
    ),
    (
        "Meteorología",
        [
            "temp_c",
            "precip_mm",
            "precip_3h_mm",
            "wind_gust_kmh",
            "is_freezing_risk",
            "is_heavy_rain",
        ],
    ),
    (
        "Geometría vial (OSM)",
        [
            "osm_highway",
            "osm_lanes",
            "osm_maxspeed",
            "osm_is_tunnel",
            "osm_is_bridge",
            "osm_is_link",
        ],
    ),
]

_CATEGORICAL_NEUTRAL_VALUES: dict[str, str] = {
    "incidence_type": "DESCONOCIDO",
    "cause": "DESCONOCIDO",
    "province": "OTRA",
    "road_clean": "DESCONOCIDA",
    "direction_clean": "DESCONOCIDO",
    "time_slot": "mediodia",
    "osm_highway": "DESCONOCIDO",
}

_DAY_NAMES_ES = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]


def _resolve_base_feature(transformed_name: str) -> str | None:
    clean = transformed_name
    for prefix in ("cat__", "num__"):
        if clean.startswith(prefix):
            clean = clean[len(prefix) :]
            break
    # Match longest known model feature prefix (handles OHE suffixes like road_clean_A-8)
    for feat in sorted(ALL_MODEL_FEATURES, key=len, reverse=True):
        if clean == feat or clean.startswith(f"{feat}_"):
            return feat
    return None


def _group_for_feature(feature_name: str) -> str:
    for group_label, cols in SEMANTIC_FEATURE_GROUPS:
        if feature_name in cols:
            return group_label
    return feature_name


def extract_global_feature_importances(model: Any) -> dict[str, float]:
    """Aggregate tree importances or linear weights into human-readable semantic groups."""
    if model is None:
        return {}

    named_steps = getattr(model, "named_steps", None)
    preprocessor = named_steps.get("preprocessor") if named_steps else None
    classifier = named_steps.get("classifier", model) if named_steps else model

    raw_weights: np.ndarray | None = None
    if hasattr(classifier, "feature_importances_"):
        raw_weights = np.asarray(classifier.feature_importances_, dtype=float)
    elif hasattr(classifier, "coef_"):
        coef = np.asarray(classifier.coef_, dtype=float)
        raw_weights = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)

    if raw_weights is None or raw_weights.size == 0:
        return {}

    feature_names: list[str] | None = None
    if preprocessor is not None and hasattr(preprocessor, "get_feature_names_out"):
        try:
            feature_names = [str(n) for n in preprocessor.get_feature_names_out()]
        except Exception:
            feature_names = None

    if feature_names is None or len(feature_names) != len(raw_weights):
        return {}

    grouped: dict[str, float] = {}
    for fname, weight in zip(feature_names, raw_weights, strict=False):
        base = _resolve_base_feature(fname)
        if not base:
            continue
        label = _group_for_feature(base)
        grouped[label] = grouped.get(label, 0.0) + float(max(weight, 0.0))

    total = sum(grouped.values())
    if total <= 0:
        return {}

    normalized = {k: round(v / total, 4) for k, v in grouped.items()}
    return dict(sorted(normalized.items(), key=lambda kv: kv[1], reverse=True))


def _format_group_value(group_label: str, feat_row: pd.Series) -> str:
    if group_label == "Tipo de incidencia":
        return str(feat_row.get("incidence_type", "-"))
    if group_label == "Causa reportada":
        return str(feat_row.get("cause", "-"))
    if group_label == "Carretera":
        return str(feat_row.get("road_clean", "-"))
    if group_label == "Sentido":
        return str(feat_row.get("direction_clean", "-"))
    if group_label == "Provincia":
        return str(feat_row.get("province", "-"))
    if group_label == "Tramo / PK":
        pk = feat_row.get("pk_start")
        seg = feat_row.get("segment_length_km")
        if pd.notna(pk):
            seg_txt = f" ({float(seg):.1f} km)" if pd.notna(seg) and float(seg) > 0 else ""
            return f"PK {float(pk):.1f}{seg_txt}"
        return "Sin PK"
    if group_label == "Ubicación GPS":
        lat, lon = feat_row.get("latitude"), feat_row.get("longitude")
        if pd.notna(lat) and pd.notna(lon):
            return f"{float(lat):.3f}, {float(lon):.3f}"
        return "Sin coordenadas"
    if group_label == "Franja horaria":
        hour = feat_row.get("hour")
        slot = str(feat_row.get("time_slot", ""))
        return f"{int(hour):02d}:00 ({slot})" if pd.notna(hour) else slot or "-"
    if group_label == "Día / Estacionalidad":
        dow = feat_row.get("day_of_week")
        month = feat_row.get("month")
        day_txt = _DAY_NAMES_ES[int(dow)] if pd.notna(dow) and 0 <= int(dow) < 7 else "-"
        m_txt = f"mes {int(month)}" if pd.notna(month) else ""
        return f"{day_txt}, {m_txt}".strip(", ")
    if group_label == "Meteorología":
        temp = feat_row.get("temp_c")
        precip = feat_row.get("precip_mm")
        wind = feat_row.get("wind_gust_kmh")
        parts: list[str] = []
        if pd.notna(temp):
            parts.append(f"{float(temp):.1f} °C")
        if pd.notna(precip) and float(precip) > 0:
            parts.append(f"{float(precip):.1f} mm/h")
        if pd.notna(wind) and float(wind) >= 40:
            parts.append(f"racha {float(wind):.0f} km/h")
        return " · ".join(parts) if parts else "Tiempo estable / N/D"
    if group_label == "Geometría vial (OSM)":
        hw = str(feat_row.get("osm_highway") or "-")
        lanes = feat_row.get("osm_lanes")
        spd = feat_row.get("osm_maxspeed")
        parts_osm: list[str] = [hw] if hw and hw != "DESCONOCIDO" else []
        if pd.notna(lanes):
            parts_osm.append(f"{int(lanes)} carriles")
        if pd.notna(spd):
            parts_osm.append(f"{int(spd)} km/h")
        if feat_row.get("osm_is_tunnel") == 1:
            parts_osm.append("túnel")
        return " · ".join(parts_osm) if parts_osm else "Sin cruce OSM"
    return "-"


def explain_single_prediction(
    model: Any,
    features_row_df: pd.DataFrame,
    predicted_class: str,
    base_proba: float,
    top_k: int = 4,
) -> list[dict[str, Any]]:
    """Compute local semantic-group contributions in one vectorized predict_proba call."""
    if model is None or not hasattr(model, "predict_proba") or features_row_df.empty:
        return []

    aligned_base = align_features_for_model(model, features_row_df.iloc[[0]])
    classes = [str(c) for c in getattr(model, "classes_", [])]
    if predicted_class not in classes:
        return []
    class_idx = classes.index(predicted_class)

    feat_row = features_row_df.iloc[0]
    perturbed_rows: list[pd.Series] = []
    group_meta: list[tuple[str, str]] = []

    base_series = aligned_base.iloc[0]
    for group_label, cols in SEMANTIC_FEATURE_GROUPS:
        present_cols = [c for c in cols if c in aligned_base.columns]
        if not present_cols:
            continue
        row_copy = base_series.copy()
        for col in present_cols:
            if col == "hour" and group_label == "Franja horaria":
                row_copy[col] = 12
            elif col in _CATEGORICAL_NEUTRAL_VALUES:
                row_copy[col] = _CATEGORICAL_NEUTRAL_VALUES[col]
            else:
                row_copy[col] = np.nan
        perturbed_rows.append(row_copy)
        group_meta.append((group_label, _format_group_value(group_label, feat_row)))

    if not perturbed_rows:
        return []

    batch_df = pd.DataFrame(perturbed_rows, columns=aligned_base.columns)
    try:
        probs = model.predict_proba(batch_df)[:, class_idx]
    except Exception as exc:
        logger.debug("Local XAI occlusion failed: %s", exc)
        return []

    factors: list[dict[str, Any]] = []
    for (group_label, display_val), p_occ in zip(group_meta, probs, strict=False):
        impact = round(float(base_proba - float(p_occ)), 4)
        if abs(impact) < 0.002:
            continue
        factors.append(
            {
                "feature": group_label,
                "value": display_val,
                "impact": impact,
                "direction": "up" if impact >= 0 else "down",
            }
        )

    factors.sort(key=lambda item: abs(item["impact"]), reverse=True)
    return factors[:top_k]


def compute_semantic_permutation_importances(
    model: Any,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    n_repeats: int = 5,
    random_state: int = 42,
) -> dict[str, float]:
    """Compute out-of-sample permutation importance by semantic group (mitigates Gini bias)."""
    if model is None or X_val.empty or len(X_val) != len(y_val):
        return extract_global_feature_importances(model)

    X_aligned = align_features_for_model(model, X_val)
    try:
        base_f1 = float(f1_score(y_val, model.predict(X_aligned), average="macro", zero_division=0))
    except Exception:
        return extract_global_feature_importances(model)

    rng = np.random.default_rng(random_state)
    grouped_drops: dict[str, float] = {}

    for group_label, cols in SEMANTIC_FEATURE_GROUPS:
        present = [c for c in cols if c in X_aligned.columns]
        if not present:
            continue
        scores: list[float] = []
        for _ in range(max(n_repeats, 1)):
            df_perm = X_aligned.copy()
            perm_idx = rng.permutation(len(X_aligned))
            df_perm[present] = X_aligned[present].iloc[perm_idx].to_numpy()
            perm_f1 = float(
                f1_score(y_val, model.predict(df_perm), average="macro", zero_division=0)
            )
            scores.append(perm_f1)
        drop = max(0.0, base_f1 - float(np.mean(scores)))
        if drop > 0.0:
            grouped_drops[group_label] = drop

    total = sum(grouped_drops.values())
    if total <= 0.0:
        return extract_global_feature_importances(model)

    normalized = {k: round(v / total, 4) for k, v in grouped_drops.items()}
    return dict(sorted(normalized.items(), key=lambda kv: kv[1], reverse=True))


class ServingState:
    """Holds the active scikit-learn pipeline loaded from MLflow and DB logging engine."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.lock = threading.RLock()
        self._osm_lock = threading.Lock()
        self.model: Any = None
        self.model_version: str | None = None
        self.run_id: str | None = None
        self.metrics: dict[str, float] = {}
        self.feature_importances: dict[str, float] = {}
        self.feature_set_version: str | None = None
        self.n_features: int | None = None
        self.permutation_importances: dict[str, float] = {}
        self.evaluation_summary: dict[str, Any] = {}
        self.loaded_at: str | None = None
        self._engine: Engine | None = None
        self._osm_index: Any = None
        self._osm_checked_at: float = 0.0

    def get_osm_index(self, refresh: bool = False) -> Any:
        """Lazily load cached OSMRoadIndex from dw.osm_road_segments (retries if empty)."""
        import time

        now = time.monotonic()
        if refresh or (self._osm_index is None and (now - self._osm_checked_at) >= 60.0):
            from traffic_mlops.ingestion.osm_loader import OSMRoadIndex

            with self._osm_lock:
                if refresh or (
                    self._osm_index is None and (time.monotonic() - self._osm_checked_at) >= 60.0
                ):
                    self._osm_index = OSMRoadIndex.from_engine(self.engine)
                    self._osm_checked_at = time.monotonic()
        return self._osm_index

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
            importances = extract_global_feature_importances(loaded_model)
            run_params = run.data.params or {}
            feat_ver = run_params.get("feature_set_version")
            raw_nf = run_params.get("n_features")
            n_feat = int(raw_nf) if raw_nf and str(raw_nf).isdigit() else None

            perm_imp: dict[str, float] = {}
            eval_summary: dict[str, Any] = {}
            try:
                eval_artifacts = {a.path for a in client.list_artifacts(mv.run_id, "evaluation")}
            except Exception:
                eval_artifacts = set()

            if "evaluation/permutation_importances.json" in eval_artifacts:
                try:
                    perm_path = mlflow.artifacts.download_artifacts(
                        run_id=mv.run_id,
                        artifact_path="evaluation/permutation_importances.json",
                    )
                    perm_imp = json.loads(Path(perm_path).read_text(encoding="utf-8"))
                except Exception:
                    perm_imp = {}
            if "evaluation/evaluation_summary.json" in eval_artifacts:
                try:
                    eval_path = mlflow.artifacts.download_artifacts(
                        run_id=mv.run_id, artifact_path="evaluation/evaluation_summary.json"
                    )
                    eval_summary = json.loads(Path(eval_path).read_text(encoding="utf-8"))
                except Exception:
                    eval_summary = {}

            with self.lock:
                self.model = loaded_model
                self.model_version = str(mv.version)
                self.run_id = mv.run_id
                self.metrics = {k: float(v) for k, v in run.data.metrics.items()}
                self.feature_importances = importances
                self.feature_set_version = feat_ver
                self.n_features = n_feat
                self.permutation_importances = perm_imp or dict(importances)
                self.evaluation_summary = eval_summary
                self.loaded_at = datetime.now(UTC).isoformat()
            threading.Thread(
                target=self.get_osm_index,
                kwargs={"refresh": True},
                daemon=True,
            ).start()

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
    """Align feature columns to a model's expected schema across v1/v2 versions."""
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
