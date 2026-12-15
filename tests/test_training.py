"""Tests for model training, Walk-Forward CV, and 3-rule zero-leakage promotion policy."""

from __future__ import annotations

import numpy as np
import pandas as pd

from traffic_mlops.training.evaluate import decide_champion_promotion, should_promote_champion
from traffic_mlops.training.train import train_and_register


def _make_synthetic_dataset(n: int = 120, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    provinces = rng.choice(["BIZKAIA", "GIPUZKOA", "ARABA"], size=n)
    types = rng.choice(["Accidente", "Obras", "Seguridad vial", "Retención"], size=n)
    causes = rng.choice(["Alcance", "Obras", "Avería", "Circulación intensa"], size=n)
    roads = rng.choice(["A-8", "AP-8", "N-1", "AP-1", "BI-636"], size=n)
    hours = rng.integers(0, 24, size=n)

    labels = []
    for inc_type, hour in zip(types, hours, strict=False):
        if inc_type == "Accidente" and 7 <= hour <= 20:
            labels.append("ALTA")
        elif inc_type in ("Retención", "Seguridad vial"):
            labels.append("MEDIA")
        else:
            labels.append("BAJA")

    dates = pd.date_range("2026-10-01", periods=n, freq="6h", tz="UTC")
    return pd.DataFrame(
        {
            "incidence_type": types,
            "cause": causes,
            "province": provinces,
            "road": roads,
            "direction": rng.choice(["Irun", "Bilbao", "Vitoria"], size=n),
            "latitude": rng.uniform(42.7, 43.35, size=n),
            "longitude": rng.uniform(-3.1, -1.8, size=n),
            "pk_start": rng.uniform(0, 140, size=n),
            "pk_end": rng.uniform(0, 145, size=n),
            "start_date": dates,
            "raw_date": dates.date,
            "severity_label": labels,
        }
    )


def test_should_promote_champion_gate() -> None:
    assert should_promote_champion(0.70, None) is True
    assert should_promote_champion(0.75, 0.72) is True
    assert should_promote_champion(0.71, 0.72) is False
    assert should_promote_champion(0.74, 0.72, min_improvement=0.05) is False


def test_3_rule_promotion_policy_quality_floor() -> None:
    decision = decide_champion_promotion(
        candidate_holdout_f1=0.35,
        candidate_holdout_bal_acc=0.40,
        candidate_cv_f1=0.38,
        has_existing_champion=False,
    )
    assert decision.promote is False
    assert decision.strategy == "quality_floor"


def test_3_rule_promotion_policy_zero_leakage_future_duel() -> None:
    win = decide_champion_promotion(
        candidate_holdout_f1=0.60,
        candidate_holdout_bal_acc=0.62,
        candidate_cv_f1=0.59,
        has_existing_champion=True,
        champion_clean_future_f1=0.58,
        candidate_clean_future_f1=0.63,
    )
    assert win.promote is True
    assert win.strategy == "zero_leakage_future_holdout"

    loss = decide_champion_promotion(
        candidate_holdout_f1=0.60,
        candidate_holdout_bal_acc=0.62,
        candidate_cv_f1=0.59,
        has_existing_champion=True,
        champion_clean_future_f1=0.66,
        candidate_clean_future_f1=0.63,
    )
    assert loss.promote is False
    assert loss.strategy == "zero_leakage_future_holdout"


def test_3_rule_promotion_policy_walk_forward_cv() -> None:
    # Legacy champion without CV should yield to validated Walk-Forward model
    legacy = decide_champion_promotion(
        candidate_holdout_f1=0.58,
        candidate_holdout_bal_acc=0.56,
        candidate_cv_f1=0.59,
        has_existing_champion=True,
        champion_cv_f1=None,
    )
    assert legacy.promote is True
    assert legacy.strategy == "walk_forward_cv"

    # When both have CV, challenger must beat champion CV
    better = decide_champion_promotion(
        candidate_holdout_f1=0.60,
        candidate_holdout_bal_acc=0.59,
        candidate_cv_f1=0.62,
        has_existing_champion=True,
        champion_cv_f1=0.58,
    )
    assert better.promote is True
    assert better.strategy == "walk_forward_cv"

    worse = decide_champion_promotion(
        candidate_holdout_f1=0.60,
        candidate_holdout_bal_acc=0.59,
        candidate_cv_f1=0.55,
        has_existing_champion=True,
        champion_cv_f1=0.58,
    )
    assert worse.promote is False
    assert worse.strategy == "walk_forward_cv"


def test_train_and_register_offline_trains_all_candidates() -> None:
    df = _make_synthetic_dataset(n=120)
    outcome = train_and_register(df, use_mlflow=False)
    assert outcome["best_model"] in {
        "logistic_regression",
        "random_forest",
        "hist_gradient_boosting",
    }
    assert len(outcome["all_candidates"]) == 3
    assert 0.0 <= outcome["best_metrics"]["f1_macro"] <= 1.0
    assert "cv_f1_macro_mean" in outcome["best_metrics"]
    assert outcome["train_date_range"][0] is not None
    assert outcome["feature_set_version"] == "v1_base"


def test_train_and_register_detects_v3_weather_osm_schema() -> None:
    df = _make_synthetic_dataset(n=120)
    df["temp_c"] = 12.5
    df["precip_mm"] = 1.2
    df["precip_3h_mm"] = 3.0
    df["wind_gust_kmh"] = 28.0
    df["osm_highway"] = "motorway"
    df["osm_lanes"] = 3.0
    df["osm_maxspeed"] = 120.0
    df["osm_is_tunnel"] = 0.0
    df["osm_is_bridge"] = 0.0
    df["osm_is_link"] = 0.0

    outcome = train_and_register(df, use_mlflow=False, allow_schema_upgrade=True)
    assert outcome["feature_set_version"] == "v3_weather_osm"
    assert outcome["coverage_metrics"]["weather_coverage_pct"] == 100.0
    assert outcome["coverage_metrics"]["osm_coverage_pct"] == 100.0
