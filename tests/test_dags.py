"""Structural validation tests for Airflow DAG definitions."""

from __future__ import annotations

import ast
from pathlib import Path

DAGS_DIR = Path(__file__).resolve().parents[1] / "airflow" / "dags"

EXPECTED_DAGS = {
    "dag_01_ingest_traffic.py": "01_ingest_traffic_euskadi",
    "dag_02_train_model.py": "02_train_and_register_model",
    "dag_03_monitor_drift.py": "03_monitor_data_drift",
    "dag_04_ingest_enrichment.py": "04_ingest_multimodal_enrichment",
    "dag_05_train_congestion.py": "05_train_congestion_model",
}


def test_all_expected_airflow_dags_parse_cleanly() -> None:
    for filename, expected_dag_id in EXPECTED_DAGS.items():
        dag_path = DAGS_DIR / filename
        assert dag_path.exists(), f"Missing Airflow DAG file: {dag_path}"
        source = dag_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(dag_path))
        assert tree is not None
        assert expected_dag_id in source, f"DAG ID {expected_dag_id} not found in {filename}"
