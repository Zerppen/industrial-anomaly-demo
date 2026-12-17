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
