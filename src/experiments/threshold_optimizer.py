"""Operating-point selection on validation scores, including FPR-constrained recall.

Pure numpy: takes precomputed scores/labels, never touches the model or loader.
Threshold sweeps therefore run offline on cached validation predictions without
rebuilding any memory bank.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import precision_recall_curve

def _require_both_classes(labels: np.ndarray) -> None:
    if not np.any(labels == 1) or not np.any(labels == 0):
        raise ValueError("Threshold tuning requires both normal and anomalous examples")

def operating_point(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    _require_both_classes(labels)
    predicted = scores >= threshold
    positive = labels == 1
    negative = ~positive
    tp = int(np.count_nonzero(predicted & positive))
    fp = int(np.count_nonzero(predicted & negative))
    fn = int(np.count_nonzero(~predicted & positive))
    tn = int(np.count_nonzero(~predicted & negative))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "threshold": float(threshold), "precision": float(precision),
        "recall": float(recall), "f1": float(f1),
        "true_positive": tp, "false_positive": fp,
        "false_negative": fn, "true_negative": tn,
        "false_positive_rate": float(fp / max(fp + tn, 1)),
    }

def _target_recall_threshold(labels, scores, target_recall) -> float:
    if not 0.0 < target_recall <= 1.0:
        raise ValueError("target_recall must be in (0, 1]")
    positive_scores = np.sort(scores[labels == 1])
    index = min(int(np.floor((1.0 - target_recall) * len(positive_scores))), len(positive_scores) - 1)
    return float(positive_scores[index])

def select_threshold(labels, scores, strategy, *, target_recall=None, max_fpr=None) -> dict[str, float]:
    """Pick a threshold; ``feasible`` reports whether constraints were satisfied.

    Strategies: ``target_recall``, ``f1``, or
    ``maximize_recall_under_fpr_constraint``. The latter, when no point meets
    both recall>=target_recall and fpr<=max_fpr, returns the best unconstrained
    point with ``feasible=False`` so the selector can reject the combination
    instead of silently picking it.
    """
    _require_both_classes(labels)
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=np.float64)
    if strategy == "target_recall":
        if target_recall is None:
            raise ValueError("target_recall strategy requires target_recall")
        return operating_point(labels, scores, _target_recall_threshold(labels, scores, target_recall))
    if strategy == "f1":
        precision, recall, thresholds = precision_recall_curve(labels, scores)
        f1_values = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
        best_f1 = float(np.max(f1_values))
        best_index = int(np.flatnonzero(f1_values == best_f1)[-1])  # ties -> higher threshold
        return operating_point(labels, scores, float(thresholds[best_index]))
    if strategy == "maximize_recall_under_fpr_constraint":
        if target_recall is None or max_fpr is None:
            raise ValueError("FPR-constrained strategy requires target_recall and max_fpr")
        return _select_under_fpr_constraint(labels, scores, target_recall, max_fpr)
    raise ValueError("threshold strategy must be 'target_recall', 'f1', "
                     "or 'maximize_recall_under_fpr_constraint'")

def _select_under_fpr_constraint(labels, scores, target_recall, max_fpr) -> dict[str, float]:
    if not 0.0 <= target_recall <= 1.0:
        raise ValueError("target_recall must be in [0, 1]")
    if not 0.0 <= max_fpr <= 1.0:
        raise ValueError("max_fpr must be in [0, 1]")
    feasible: list[dict[str, float]] = []
    all_points: list[dict[str, float]] = []
    for threshold in np.unique(scores):
        point = operating_point(labels, scores, float(threshold))
        all_points.append(point)
        if point["recall"] >= target_recall and point["false_positive_rate"] <= max_fpr:
            feasible.append(point)
    pool = feasible if feasible else all_points
    pool.sort(key=lambda p: (-p["recall"], p["false_positive_rate"], -p["threshold"]))
    best = dict(pool[0])
    best["feasible"] = bool(feasible)
    if not feasible:
        best["constraint_violation"] = f"no threshold reaches recall>={target_recall} with fpr<={max_fpr}"
    return best