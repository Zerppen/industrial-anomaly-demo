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

def _robust_threshold(scores: np.ndarray, threshold: float) -> float:
    """Shift a score-grid threshold to the midpoint below the next observed score.

    Picking a threshold exactly on an observed score (e.g. the lowest positive
    validation score under a recall target) is maximally fragile: any held-out
    sample scoring a hair below that one validation example flips its decision,
    while the validation operating point looks perfect. No observed score lies
    between ``threshold`` and the next lower distinct score, so the midpoint
    preserves every validation prediction (recall/FPR/F1 identical) while
    centring the decision boundary in the empty gap between the two classes.
    """
    lower = scores[scores < threshold]
    if lower.size == 0:
        return float(threshold)
    return float((float(threshold) + float(np.max(lower))) / 2.0)


def _with_robust_threshold(labels, scores, point: dict[str, float]) -> dict[str, float]:
    shifted = _robust_threshold(np.asarray(scores, dtype=np.float64), float(point["threshold"]))
    if shifted == float(point["threshold"]):
        return point
    robust = operating_point(labels, scores, shifted)
    # Preserve feasibility bookkeeping from the grid point; the shift cannot
    # change any prediction, so feasibility is unchanged.
    for key in ("feasible", "constraint_violation"):
        if key in point:
            robust[key] = point[key]
    return robust


def select_threshold(labels, scores, strategy, *, target_recall=None, max_fpr=None) -> dict[str, float]:
    """Pick a threshold; ``feasible`` reports whether constraints were satisfied.

    Strategies: ``target_recall``, ``f1``, or
    ``maximize_recall_under_fpr_constraint``. The latter, when no point meets
    both recall>=target_recall and fpr<=max_fpr, returns the best unconstrained
    point with ``feasible=False`` so the selector can reject the combination
    instead of silently picking it.

    The returned threshold is centred in the score gap below the selected grid
    point (see ``_robust_threshold``), so it does not sit exactly on a single
    validation example's score.
    """
    _require_both_classes(labels)
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=np.float64)
    if strategy == "target_recall":
        if target_recall is None:
            raise ValueError("target_recall strategy requires target_recall")
        point = operating_point(labels, scores, _target_recall_threshold(labels, scores, target_recall))
    elif strategy == "f1":
        precision, recall, thresholds = precision_recall_curve(labels, scores)
        f1_values = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
        best_f1 = float(np.max(f1_values))
        best_index = int(np.flatnonzero(f1_values == best_f1)[-1])  # ties -> higher threshold
        point = operating_point(labels, scores, float(thresholds[best_index]))
    elif strategy == "maximize_recall_under_fpr_constraint":
        if target_recall is None or max_fpr is None:
            raise ValueError("FPR-constrained strategy requires target_recall and max_fpr")
        point = _select_under_fpr_constraint(labels, scores, target_recall, max_fpr)
    else:
        raise ValueError("threshold strategy must be 'target_recall', 'f1', "
                         "or 'maximize_recall_under_fpr_constraint'")
    return _with_robust_threshold(labels, scores, point)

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