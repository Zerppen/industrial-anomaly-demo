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

def test_threshold_is_centred_in_score_gap_not_on_an_example() -> None:
    # The raw grid point sits exactly on the lowest positive score; the
    # returned threshold must be the midpoint to the next lower observed
    # score, with identical validation predictions.
    labels, scores = _scores()
    point = threshold_optimizer.select_threshold(labels, scores, "target_recall", target_recall=0.9)
    assert point["threshold"] not in set(float(s) for s in scores)
    assert point["recall"] >= 0.9 - 1e-9
    # Gap centring must not change any validation prediction vs the raw grid point.
    raw = threshold_optimizer._target_recall_threshold(labels, scores, 0.9)
    grid = threshold_optimizer.operating_point(labels, scores, raw)
    assert point["recall"] == grid["recall"]
    assert point["false_positive_rate"] == grid["false_positive_rate"]
    assert point["threshold"] < raw  # centred below the observed score


def test_fpr_constraint_threshold_preserves_metrics_after_gap_centring() -> None:
    labels, scores = _scores()
    point = threshold_optimizer.select_threshold(
        labels, scores, "maximize_recall_under_fpr_constraint",
        target_recall=0.8, max_fpr=0.5,
    )
    assert point["feasible"] is True
    assert point["recall"] >= 0.8
    assert point["false_positive_rate"] <= 0.5
    assert point["threshold"] not in set(float(s) for s in scores)


def test_fpr_constraint_infeasible_is_flagged() -> None:
    labels, scores = _scores()
    point = threshold_optimizer.select_threshold(
        labels, scores, "maximize_recall_under_fpr_constraint",
        target_recall=1.0, max_fpr=0.0,  # impossible with overlap
    )
    assert point["feasible"] is False
    assert "constraint_violation" in point