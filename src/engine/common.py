"""Shared configuration, model construction, and path helpers for the engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from src.models.patchcore import PatchCore, resolve_device

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path is not None else DEFAULT_CONFIG
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    for section, key in (("data", "root"), ("outputs", "root")):
        value = Path(config[section][key])
        config[section][key] = value if value.is_absolute() else PROJECT_ROOT / value
    return config


def apply_overrides(
    config: dict[str, Any],
    *,
    data_root: str | Path | None = None,
    device: str | None = None,
    batch_size: int | None = None,
    workers: int | None = None,
    image_size: int | None = None,
    epochs: int | None = None,
    memory_bank_size: int | None = None,
    coreset_strategy: str | None = None,
    coreset_candidate_size: int | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Apply CLI overrides to the shared YAML configuration in place."""
    if data_root is not None:
        root = Path(data_root).expanduser()
        config["data"]["root"] = root if root.is_absolute() else PROJECT_ROOT / root
    if device is not None:
        config["runtime"]["device"] = device
    if batch_size is not None:
        config["training"]["batch_size"] = batch_size
        config["evaluation"]["batch_size"] = batch_size
    if workers is not None:
        config["runtime"]["num_workers"] = workers
    if image_size is not None:
        config["data"]["image_size"] = image_size
    if epochs is not None:
        config["training"]["epochs"] = epochs
    if memory_bank_size is not None:
        config["model"]["memory_bank_size"] = memory_bank_size
    if coreset_strategy is not None:
        config["model"]["coreset_strategy"] = coreset_strategy
    if coreset_candidate_size is not None:
        config["model"]["coreset_candidate_size"] = coreset_candidate_size
    if seed is not None:
        config["seed"] = seed
    return config


def build_model(config: dict[str, Any], device_override: str | None = None) -> PatchCore:
    runtime = config["runtime"]
    model_config = config["model"]
    requested_device = device_override or runtime.get("device", "auto")
    device = resolve_device(requested_device)
    return PatchCore(
        device=device,
        pretrained=bool(model_config.get("pretrained", True)),
        backbone=str(model_config.get("backbone", "resnet18")),
        layers=tuple(model_config.get("layers", ("layer2", "layer3"))),
        num_neighbors=int(model_config.get("num_neighbors", 1)),
    )


def checkpoint_path(config: dict[str, Any], category: str) -> Path:
    return Path(config["outputs"]["root"]) / "checkpoints" / category / "patchcore.pt"
