import pytest

from src.experiments.model_selector import NoFeasibleModelError, rank, select

def _result(recall=0.99, fpr=0.02, latency=50.0, mb=10.0, feasible=True,
            auc=0.95, precision=0.9):
    return {
        "image": {"recall": recall, "precision": precision, "f1": 0.94,
                  "roc_auc": auc, "false_positive_rate": fpr},
        "pixel": {"recall": 0.8, "precision": 0.7, "f1": 0.74, "roc_auc": 0.88},
        "image_threshold": {"feasible": feasible, "threshold": 0.5},
        "inference_latency_ms": latency,
        "memory_bank_size_mb": mb,
    }

OBJ = {"primary_metric": "image_recall", "target_recall": 0.99}
CON = {"max_fpr": 0.05, "max_inference_latency_ms": 100, "max_memory_bank_size_mb": 512}
# Loose constraints so tie-breaker tests keep every candidate feasible and
# actually exercise the ranking logic (fpr must stay <= max_fpr).
CON_LOOSE = {"max_fpr": 0.2, "max_inference_latency_ms": 100,
             "max_memory_bank_size_mb": 512}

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


def test_tie_break_by_auroc_when_recall_saturated() -> None:
    # Both reach recall 1.0 under the constraint; the lower-AUROC one is listed
    # first. Without the tie-breaker it would win; with it, the 0.96 model wins.
    low = _result(recall=1.0, fpr=0.1, auc=0.90, precision=0.83)
    high = _result(recall=1.0, fpr=0.1, auc=0.96, precision=0.83)
    winner = select([low, high], OBJ, CON_LOOSE)
    assert winner["image"]["roc_auc"] == 0.96


def test_tie_break_by_precision_when_recall_and_auroc_equal() -> None:
    low_p = _result(recall=1.0, fpr=0.18, auc=0.95, precision=0.70)
    high_p = _result(recall=1.0, fpr=0.10, auc=0.95, precision=0.83)
    winner = select([low_p, high_p], OBJ, CON_LOOSE)
    assert winner["image"]["precision"] == 0.83


def test_primary_metric_still_dominates_tie_breakers() -> None:
    # A higher primary metric must win even if its AUROC is lower.
    higher_recall = _result(recall=1.0, fpr=0.1, auc=0.90)
    lower_recall = _result(recall=0.95, fpr=0.05, auc=0.99)
    winner = select([lower_recall, higher_recall], OBJ, CON_LOOSE)
    assert winner["image"]["recall"] == 1.0