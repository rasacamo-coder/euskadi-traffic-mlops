"""Evaluation metrics and champion/challenger promotion gate."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: np.ndarray | list[str],
    y_pred: np.ndarray | list[str],
    y_proba: np.ndarray | None = None,
    classes: list[str] | None = None,
) -> dict[str, float]:
    """Compute robust metrics for both binary and multiclass severity prediction."""
    metrics: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }

    if y_proba is not None and classes is not None and len(classes) >= 2:
        unique_true = set(y_true)
        try:
            if len(classes) == 2 and len(unique_true) == 2:
                y_bin = np.array([1 if y == classes[1] else 0 for y in y_true])
                metrics["roc_auc"] = float(roc_auc_score(y_bin, y_proba[:, 1]))
            elif len(classes) > 2 and len(unique_true) == len(classes):
                metrics["roc_auc_ovr"] = float(
                    roc_auc_score(y_true, y_proba, multi_class="ovr", labels=classes)
                )
        except ValueError:
            # Safely skip ROC-AUC if a rare class is absent in the evaluation split
            pass

    return metrics


def build_evaluation_summary(
    y_true: np.ndarray | list[str],
    y_pred: np.ndarray | list[str],
    classes: list[str],
) -> dict[str, Any]:
    """Build JSON-serializable confusion matrix and per-class classification report."""
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    report = classification_report(
        y_true, y_pred, labels=classes, output_dict=True, zero_division=0
    )
    return {
        "labels": classes,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }


def should_promote_champion(
    candidate_score: float,
    current_champion_score: float | None,
    min_improvement: float = 0.0,
) -> bool:
    """Quality gate: promote challenger only if there is no champion or it beats current score."""
    if current_champion_score is None:
        return True
    return candidate_score >= (current_champion_score + min_improvement)
