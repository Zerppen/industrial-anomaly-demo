import numpy as np

from src.experiments.metrics import classification_metrics

def test_metrics_at_perfect_separation() -> None:
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    m = classification_metrics(labels, scores, 0.5)
    assert m["recall"] == 1.0
    assert m["false_positive_rate"] == 0.0
    assert m["roc_auc"] == 1.0
    assert m["confusion_matrix"] == [[2, 0], [0, 2]]

def test_auc_none_with_single_class() -> None:
    labels = np.array([0, 0])
    scores = np.array([0.1, 0.2])
    assert classification_metrics(labels, scores, 0.5)["roc_auc"] is None