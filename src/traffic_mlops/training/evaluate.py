"""Evaluation metrics and 3-rule Champion/Challenger promotion policy."""

from __future__ import annotations

from dataclasses import dataclass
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


@dataclass(frozen=True)
class PromotionDecision:
    promote: bool
    strategy: str
    reason: str
    candidate_score: float
    champion_score: float | None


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
    """Simple score comparison helper kept for backwards compatibility."""
    if current_champion_score is None:
        return True
    return candidate_score >= (current_champion_score + min_improvement)


def decide_champion_promotion(
    *,
    candidate_holdout_f1: float,
    candidate_holdout_bal_acc: float,
    candidate_cv_f1: float | None,
    has_existing_champion: bool,
    champion_clean_future_f1: float | None = None,
    candidate_clean_future_f1: float | None = None,
    champion_cv_f1: float | None = None,
    champion_legacy_holdout_f1: float | None = None,
    min_f1_floor: float = 0.45,
    min_bal_acc_floor: float = 0.45,
    min_improvement: float = 0.0,
) -> PromotionDecision:
    """Apply the 3-rule zero-leakage promotion policy.

    Rule 1 (Quality Floor):
        Reject any model below minimum holdout f1_macro / balanced_accuracy.
    Rule 2 (Zero-Leakage Future Holdout Duel):
        When >=30 strictly unseen future rows exist (date > champion.train_end_date),
        compare challenger vs champion on those exact rows.
    Rule 3 (Walk-Forward CV Comparison):
        When expanding history on the same day without enough strictly future rows,
        avoid a leaky duel and compare Walk-Forward CV mean F1 instead.
    """
    # Rule 1: Quality Floor
    if candidate_holdout_f1 < min_f1_floor or candidate_holdout_bal_acc < min_bal_acc_floor:
        return PromotionDecision(
            promote=False,
            strategy="quality_floor",
            reason=(
                f"Candidate below quality floor (f1={candidate_holdout_f1:.4f} < {min_f1_floor} "
                f"or bal_acc={candidate_holdout_bal_acc:.4f} < {min_bal_acc_floor})."
            ),
            candidate_score=candidate_holdout_f1,
            champion_score=champion_clean_future_f1 or champion_cv_f1,
        )

    if not has_existing_champion:
        return PromotionDecision(
            promote=True,
            strategy="initial_promotion",
            reason="No active @champion exists yet; promoting first validated model.",
            candidate_score=candidate_cv_f1 or candidate_holdout_f1,
            champion_score=None,
        )

    # Rule 2: Zero-Leakage Future Duel
    if champion_clean_future_f1 is not None and candidate_clean_future_f1 is not None:
        wins = candidate_clean_future_f1 >= (champion_clean_future_f1 + min_improvement)
        return PromotionDecision(
            promote=wins,
            strategy="zero_leakage_future_holdout",
            reason=(
                f"Zero-leakage future duel: challenger={candidate_clean_future_f1:.4f} vs "
                f"champion={champion_clean_future_f1:.4f} (min_imp={min_improvement})."
            ),
            candidate_score=candidate_clean_future_f1,
            champion_score=champion_clean_future_f1,
        )

    # Rule 3: Walk-Forward CV comparison (no strictly future rows available yet)
    if candidate_cv_f1 is not None:
        if champion_cv_f1 is None:
            return PromotionDecision(
                promote=True,
                strategy="walk_forward_cv",
                reason=(
                    f"Existing @champion lacks Walk-Forward CV; promoting validated challenger "
                    f"(cv_f1_macro_mean={candidate_cv_f1:.4f})."
                ),
                candidate_score=candidate_cv_f1,
                champion_score=None,
            )
        wins = candidate_cv_f1 >= (champion_cv_f1 + min_improvement)
        return PromotionDecision(
            promote=wins,
            strategy="walk_forward_cv",
            reason=(
                f"Walk-Forward CV comparison: challenger={candidate_cv_f1:.4f} vs "
                f"champion={champion_cv_f1:.4f} (min_imp={min_improvement})."
            ),
            candidate_score=candidate_cv_f1,
            champion_score=champion_cv_f1,
        )

    # Fallback if neither has CV nor future rows
    wins = should_promote_champion(
        candidate_holdout_f1, champion_legacy_holdout_f1, min_improvement=min_improvement
    )
    return PromotionDecision(
        promote=wins,
        strategy="holdout_fallback",
        reason=(
            f"Holdout fallback comparison: challenger={candidate_holdout_f1:.4f} vs "
            f"champion={champion_legacy_holdout_f1}."
        ),
        candidate_score=candidate_holdout_f1,
        champion_score=champion_legacy_holdout_f1,
    )
