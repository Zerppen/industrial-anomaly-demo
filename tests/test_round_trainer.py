from src.experiments import searcher

R1 = {
    "name": "bank",
    "coreset_sampling": ["random", "kcenter"],
    "memory_bank_size": [10000, 25000],
    "num_neighbors": 9,
}
R2 = {"name": "op", "num_neighbors": [3, 9, 15]}

def test_round1_uses_defaults_for_unspecified_axes():
    trials = searcher.expand_round(R1)
    assert len(trials) == 4  # 2 sampling x 2 bank sizes
    for t in trials:
        assert t["backbone"] == "wide_resnet50_2"
        assert list(t["layers"]) == ["layer2", "layer3"]
        assert t["image_size"] == 256
        assert t["num_neighbors"] == 9

def test_round2_pins_axes_to_previous_winner():
    winner = searcher.trial_to_json({
        "backbone": "wide_resnet50_2", "layers": ("layer2", "layer3"),
        "image_size": 256, "pretrained": True, "coreset_sampling": "kcenter",
        "coreset_sampling_ratio": 0.1, "memory_bank_size": 25000,
        "coreset_candidate_size": 100000, "num_neighbors": 9,
    })
    trials = searcher.expand_round(R2, winner)
    assert len(trials) == 3
    for t in trials:
        assert t["coreset_sampling"] == "kcenter"
        assert t["memory_bank_size"] == 25000
        assert t["backbone"] == "wide_resnet50_2"

def test_trial_capacity_absolute_overrides_ratio():
    t = {"memory_bank_size": 25000, "coreset_sampling_ratio": 0.5}
    assert searcher.trial_capacity(t, total_patches=1_000_000) == 25000

def test_trial_capacity_falls_back_to_ratio():
    t = {"memory_bank_size": None, "coreset_sampling_ratio": 0.1}
    assert searcher.trial_capacity(t, total_patches=921600) == 92160

def test_bank_key_distinguishes_absolute_sizes():
    base = {"backbone": "wide_resnet50_2", "layers": ("layer2", "layer3"),
            "image_size": 256, "pretrained": True, "coreset_sampling": "random",
            "coreset_sampling_ratio": 0.1, "coreset_candidate_size": 40000,
            "num_neighbors": 9}
    a = dict(base, memory_bank_size=10000)
    b = dict(base, memory_bank_size=25000)
    c = dict(base, memory_bank_size=None)
    assert searcher.bank_key(a, 42) != searcher.bank_key(b, 42)
    # None (ratio-based) must not collide with an absolute-size bank
    assert searcher.bank_key(a, 42) != searcher.bank_key(c, 42)