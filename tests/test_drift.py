"""Tests for Evidently data drift calculation and synthetic drift detection."""

from __future__ import annotations

import numpy as np
import pandas as pd

from traffic_mlops.features.preprocessing import extract_features
from traffic_mlops.monitoring.drift import apply_synthetic_drift, compute_drift_report


def _build_reference_features(n: int = 120, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    raw_df = pd.DataFrame(
        {
            "incidence_type": rng.choice(["Accidente", "Obras", "Seguridad vial"], size=n),
            "cause": rng.choice(["Alcance", "Obras", "Avería"], size=n),
            "province": rng.choice(["BIZKAIA", "GIPUZKOA", "ARABA"], size=n),
            "road": rng.choice(["A-8", "AP-8", "N-1", "BI-636"], size=n),
            "direction": rng.choice(["Irun", "Bilbao", "Vitoria"], size=n),
            "latitude": rng.uniform(42.8, 43.35, size=n),
            "longitude": rng.uniform(-3.1, -1.8, size=n),
            "pk_start": rng.uniform(5, 80, size=n),
            "pk_end": rng.uniform(5, 82, size=n),
            "hour": rng.integers(8, 21, size=n),
            "day_of_week": rng.integers(0, 7, size=n),
            "month": rng.integers(4, 10, size=n),
        }
    )
    return extract_features(raw_df)


def test_evidently_detects_synthetic_drift() -> None:
    ref = _build_reference_features(n=120, seed=11)
    cur_clean = _build_reference_features(n=100, seed=12)
    cur_drifted = apply_synthetic_drift(cur_clean, seed=99)

    clean_summary, _ = compute_drift_report(ref, cur_clean)
    drifted_summary, _ = compute_drift_report(ref, cur_drifted)

    assert drifted_summary["dataset_drift"] is True
    assert drifted_summary["drift_share"] > clean_summary["drift_share"]
    assert drifted_summary["n_drifted_columns"] >= 3
    assert len(drifted_summary["columns"]) == drifted_summary["n_total_columns"]
