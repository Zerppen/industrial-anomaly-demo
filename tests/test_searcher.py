from src.experiments.searcher import (bank_key, build_trial_model, expand_grid,
                                       feature_key, group_by_feature, scoring_key)

SEARCH = {
    "backbone": ["wide_resnet50_2"],
    "layers": [["layer2", "layer3"]],
    "image_size": [256],
    "coreset_sampling": ["random", "kcenter"],
    "coreset_sampling_ratio": [0.05, 0.10],
    "num_neighbors": [3, 9],
}

def test_expand_grid_size() -> None:
    assert len(expand_grid(SEARCH)) == 8

def test_all_trials_share_one_feature_group() -> None:
    assert len(group_by_feature(expand_grid(SEARCH))) == 1

def test_scoring_key_changes_with_neighbors_but_bank_does_not() -> None:
    trials = expand_grid(SEARCH)
    same_bank = [t for t in trials if t["coreset_sampling"] == "random"
                 and t["coreset_sampling_ratio"] == 0.05]
    assert len(same_bank) == 2
    assert bank_key(same_bank[0], 42) == bank_key(same_bank[1], 42)
    assert scoring_key(same_bank[0], 42) != scoring_key(same_bank[1], 42)

def test_feature_key_differs_by_backbone() -> None:
    a = expand_grid(SEARCH)[0]
    b = dict(a); b["backbone"] = "resnet18"
    assert feature_key(a) != feature_key(b)