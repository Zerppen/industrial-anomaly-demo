"""Image- and pixel-level metric computation from cached arrays + thresholds."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

def _auc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    if np.unique(labels).size < 2:
        return None
    return float(roc_auc_score(labels, scores))

def classification_metrics(labels, scores, threshold: float) -> dict:
    labels = np.asarray(labels).astype(np.uint8)
    scores = np.asarray(scores, dtype=np.float64)
    pred = (scores >= threshold).astype(np.uint8)
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "threshold": float(threshold),
        "roc_auc": _auc(labels, scores),
        "average_precision": float(average_precision_score(labels, scores)) if labels.sum() else None,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "false_positive_rate": float(fp / max(fp + tn, 1)),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }