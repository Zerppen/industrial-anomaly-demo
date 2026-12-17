from __future__ import annotations

import numpy as np

from src.experiments import threshold_optimizer

def _scores():
    # 10 normals (low scores) and 10 anomalies (high scores), with one overlap.
    scores = np.concatenate([np.linspace(0.0, 0.5, 10), np.linspace(0.4, 1.0, 10)])
    labels = np.concatenate([np.zeros(10), np.ones(10)])
    return labels, scores

def test_target_recall_reaches_target() -> None:
    labels, scores = _scores()
    point = threshold_optimizer.select_threshold(labels, scores, "target_recall", target_recall=0.9)
    assert point["recall"] >= 0.9 - 1e-9

def test_f1_strategy_picks_a_point() -> None:
    labels, scores = _scores()
    point = threshold_optimizer.select_threshold(labels, scores, "f1")
    assert 0.0 <= point["threshold"] <= 1.0
    assert 0.0 <= point["f1"] <= 1.0

def test_fpr_constraint_feasible_case() -> None:
    labels, scores = _scores()
    point = threshold_optimizer.select_threshold(
        labels, scores, "maximize_recall_under_fpr_constraint",
        target_recall=0.8, max_fpr=0.5,
    )
    assert point["feasible"] is True
    assert point["recall"] >= 0.8
    assert point["false_positive_rate"] <= 0.5

def test_fpr_constraint_infeasible_is_flagged() -> None:
    labels, scores = _scores()
    point = threshold_optimizer.select_threshold(
        labels, scores, "maximize_recall_under_fpr_constraint",
        target_recall=1.0, max_fpr=0.0,  # impossible with overlap
    )
    assert point["feasible"] is False
    assert "constraint_violation" in point