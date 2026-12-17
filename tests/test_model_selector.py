import pytest

from src.experiments.model_selector import NoFeasibleModelError, rank, select

def _result(recall=0.99, fpr=0.02, latency=50.0, mb=10.0, feasible=True):
    return {
        "image": {"recall": recall, "precision": 0.9, "f1": 0.94,
                  "roc_auc": 0.95, "false_positive_rate": fpr},
        "pixel": {"recall": 0.8, "precision": 0.7, "f1": 0.74, "roc_auc": 0.88},
        "image_threshold": {"feasible": feasible, "threshold": 0.5},
        "inference_latency_ms": latency,
        "memory_bank_size_mb": mb,
    }

OBJ = {"primary_metric": "image_recall", "target_recall": 0.99}
CON = {"max_fpr": 0.05, "max_inference_latency_ms": 100, "max_memory_bank_size_mb": 512}

def test_select_picks_highest_recall() -> None:
    winner = select([_result(recall=0.99), _result(recall=1.0)], OBJ, CON)
    assert winner["image"]["recall"] == 1.0

def test_rejects_infeasible_threshold() -> None:
    with pytest.raises(NoFeasibleModelError):
        select([_result(feasible=False)], OBJ, CON)

def test_rejects_fpr_over_limit() -> None:
    with pytest.raises(NoFeasibleModelError):
        select([_result(fpr=0.5)], OBJ, CON)

def test_rank_separates_feasible_and_rejected() -> None:
    feasible, rejected = rank([_result(recall=0.99), _result(fpr=0.9)], OBJ, CON)
    assert len(feasible) == 1 and len(rejected) == 1

def test_unknown_primary_metric_raises() -> None:
    with pytest.raises(ValueError):
        select([_result()], {"primary_metric": "nope", "target_recall": 0.99}, CON)