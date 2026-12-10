"""Tests for model training, candidate comparison, and champion/challenger gate."""

from __future__ import annotations

import numpy as np
import pandas as pd

from traffic_mlops.training.evaluate import should_promote_champion
from traffic_mlops.training.train import train_and_register


def _make_synthetic_dataset(n: int = 120, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    provinces = rng.choice(["BIZKAIA", "GIPUZKOA", "ARABA"], size=n)
    types = rng.choice(["Accidente", "Obras", "Seguridad vial", "Retención"], size=n)
    causes = rng.choice(["Alcance", "Obras", "Avería", "Circulación intensa"], size=n)
    roads = rng.choice(["A-8", "AP-8", "N-1", "AP-1", "BI-636"], size=n)
    hours = rng.integers(0, 24, size=n)

    # Create learnable signal for severity
    labels = []
    for inc_type, hour in zip(types, hours, strict=False):
        if inc_type == "Accidente" and 7 <= hour <= 20:
            labels.append("ALTA")
        elif inc_type in ("Retención", "Seguridad vial"):
            labels.append("MEDIA")
        else:
            labels.append("BAJA")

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
            "start_date": pd.date_range("2026-10-01", periods=n, freq="6h", tz="UTC"),
            "severity_label": labels,
        }
    )


def test_should_promote_champion_gate() -> None:
    assert should_promote_champion(0.70, None) is True
    assert should_promote_champion(0.75, 0.72) is True
    assert should_promote_champion(0.71, 0.72) is False
    assert should_promote_champion(0.74, 0.72, min_improvement=0.05) is False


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
    assert outcome["champion_eval_strategy"] == "same_holdout_apples_to_apples"
