import pytest

from src.experiments.model_selector import NoFeasibleModelError, rank, select

def _result(recall=0.99, fpr=0.02, latency=50.0, mb=10.0, feasible=True,
            auc=0.95, precision=0.9, pixel_auc=0.88):
    return {
        "image": {"recall": recall, "precision": precision, "f1": 0.94,
                  "roc_auc": auc, "false_positive_rate": fpr},
        "pixel": {"recall": 0.8, "precision": 0.7, "f1": 0.74, "roc_auc": pixel_auc},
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


def test_primary_metric_image_auroc_ranks_by_auroc() -> None:
    # Direction B: among feasible candidates (both clear the recall/fpr floor),
    # ranking by image_auroc picks the higher-AUROC model even when its recall
    # is lower, because recall is already guaranteed as a hard constraint.
    auroc_obj = {"primary_metric": "image_auroc", "target_recall": 0.95}
    high_auc = _result(recall=0.96, fpr=0.10, auc=0.98, precision=0.85)
    low_auc = _result(recall=1.0, fpr=0.10, auc=0.94, precision=0.85)
    winner = select([low_auc, high_auc], auroc_obj, CON_LOOSE)
    assert winner["image"]["roc_auc"] == 0.98


def test_min_pixel_auroc_constraint_rejects_weak_pixel_model() -> None:
    con = {**CON_LOOSE, "min_pixel_auroc": 0.95}
    with pytest.raises(NoFeasibleModelError):
        select([_result(pixel_auc=0.80)], OBJ, con)
    # A model clearing the pixel floor is still selectable.
    winner = select([_result(pixel_auc=0.96)], OBJ, con)
    assert winner["pixel"]["roc_auc"] == 0.96


def test_cross_section_tie_break_prefers_higher_pixel_auroc() -> None:
    # When all image metrics tie, the model with stronger pixel detection wins.
    auroc_obj = {"primary_metric": "image_auroc", "target_recall": 0.95}
    low_pix = _result(recall=0.96, fpr=0.10, auc=0.95, precision=0.85, pixel_auc=0.90)
    high_pix = _result(recall=0.96, fpr=0.10, auc=0.95, precision=0.85, pixel_auc=0.99)
    winner = select([low_pix, high_pix], auroc_obj, CON_LOOSE)
    assert winner["pixel"]["roc_auc"] == 0.99


def test_pixel_ap_and_f1_gates_reject_weak_localisation() -> None:
    # Pixel AUROC alone is inflated by background; AP/F1 gates must reject a
    # model that clears AUROC but localises poorly.
    con = {**CON_LOOSE, "min_pixel_auroc": 0.95, "min_pixel_average_precision": 0.30,
           "min_pixel_f1": 0.30}
    weak = _result(pixel_auc=0.99)
    weak["pixel"]["average_precision"] = 0.20
    weak["pixel"]["f1"] = 0.25
    with pytest.raises(NoFeasibleModelError):
        select([weak], OBJ, con)
    strong = _result(pixel_auc=0.99)
    strong["pixel"]["average_precision"] = 0.36
    strong["pixel"]["f1"] = 0.44
    assert select([strong], OBJ, con)["pixel"]["average_precision"] == 0.36


def test_rejected_are_sorted_for_best_available_seed() -> None:
    # Both infeasible (fpr over the tight limit). The staged pipeline needs a
    # deterministic best-available seed for the next round: rejected[0] must be
    # the highest-ranked candidate by the primary metric.
    better = _result(recall=0.90, fpr=0.5, auc=0.95)
    worse = _result(recall=0.70, fpr=0.5, auc=0.80)
    feasible, rejected = rank([worse, better], OBJ, CON)
    assert not feasible
    assert len(rejected) == 2
    assert rejected[0]["image"]["recall"] == 0.90


def test_equal_primary_prefers_lower_image_fpr() -> None:
    # Candle test gap: val FPR at the constraint boundary did not generalize.
    # When primary metrics tie, prefer the candidate with FPR headroom.
    auroc_obj = {"primary_metric": "image_auroc", "target_recall": 0.95}
    at_limit = _result(recall=1.0, fpr=0.10, auc=0.98, precision=0.85, pixel_auc=0.99)
    with_headroom = _result(recall=1.0, fpr=0.05, auc=0.98, precision=0.85, pixel_auc=0.99)
    winner = select([at_limit, with_headroom], auroc_obj, CON_LOOSE)
    assert winner["image"]["false_positive_rate"] == 0.05