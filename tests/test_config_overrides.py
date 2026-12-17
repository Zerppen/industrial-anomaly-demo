from src.engine.common import PROJECT_ROOT, apply_overrides, load_config


def test_cli_overrides_update_config() -> None:
    config = apply_overrides(
        load_config(),
        data_root="datasets/visa/1cls",
        device="cpu",
        batch_size=8,
        workers=2,
        image_size=224,
        epochs=1,
        memory_bank_size=4096,
        seed=7,
    )

    assert config["data"]["root"] == PROJECT_ROOT / "datasets/visa/1cls"
    assert config["runtime"]["device"] == "cpu"
    assert config["runtime"]["num_workers"] == 2
    assert config["training"]["batch_size"] == 8
    assert config["evaluation"]["batch_size"] == 8
    assert config["data"]["image_size"] == 224
    assert config["training"]["epochs"] == 1
    assert config["model"]["memory_bank_size"] == 4096
    assert config["seed"] == 7