"""Expand a parameter grid and group trials so cached work is reused.

Three reuse keys keep expensive work from repeating:
  * feature_key (backbone, image_size, layers, pretrained) -> backbone runs once
  * bank_key    (+ sampling strategy/ratio/candidate, seed)  -> bank built once
  * scoring_key (+ num_neighbors)                            -> val scored once
Changing only a threshold strategy/param reuses everything and runs offline.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from typing import Any

from src.models.patchcore import PatchCore, resolve_device

Trial = dict[str, Any]

_GRID_KEYS = (
    "backbone", "layers", "image_size", "pretrained",
    "coreset_sampling", "coreset_sampling_ratio", "num_neighbors",
)

def expand_grid(search: dict[str, Any]) -> list[Trial]:
    axes = {
        "backbone": list(search.get("backbone", ["wide_resnet50_2"])),
        "layers": [tuple(l) for l in search.get("layers", [["layer2", "layer3"]])],
        "image_size": list(search.get("image_size", [256])),
        "pretrained": [bool(search.get("pretrained", True))],
        "coreset_sampling": list(search.get("coreset_sampling", ["random"])),
        "coreset_sampling_ratio": list(search.get("coreset_sampling_ratio", [0.1])),
        "num_neighbors": list(search.get("num_neighbors", [9])),
    }
    trials: list[Trial] = []
    for combo in itertools.product(*(axes[k] for k in _GRID_KEYS)):
        trial = dict(zip(_GRID_KEYS, combo))
        trial["coreset_candidate_size"] = int(search.get("coreset_candidate_size", 40000))
        trials.append(trial)
    seen: set[str] = set()
    unique: list[Trial] = []
    for trial in trials:
        key = json.dumps(trial, sort_keys=True, default=str)
        if key not in seen:
            seen.add(key)
            unique.append(trial)
    return unique

def _hash(obj: Any) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:12]

def feature_key(trial: Trial) -> str:
    return _hash({
        "backbone": trial["backbone"], "image_size": trial["image_size"],
        "layers": list(trial["layers"]), "pretrained": trial["pretrained"],
    })

def bank_key(trial: Trial, seed: int) -> str:
    return _hash({
        "feature": feature_key(trial),
        "coreset_sampling": trial["coreset_sampling"],
        "coreset_sampling_ratio": trial["coreset_sampling_ratio"],
        "coreset_candidate_size": trial["coreset_candidate_size"],
        "seed": int(seed),
    })

def scoring_key(trial: Trial, seed: int) -> str:
    return _hash({"bank": bank_key(trial, seed), "num_neighbors": int(trial["num_neighbors"])})

def group_by_feature(trials: list[Trial]) -> dict[str, list[Trial]]:
    groups: dict[str, list[Trial]] = {}
    for trial in trials:
        groups.setdefault(feature_key(trial), []).append(trial)
    return groups

def build_trial_model(trial: Trial, runtime: dict[str, Any],
                      device_override: str | None = None) -> PatchCore:
    device = resolve_device(device_override or runtime.get("device", "auto"))
    return PatchCore(
        device=device, pretrained=bool(trial["pretrained"]),
        backbone=str(trial["backbone"]), layers=tuple(trial["layers"]),
        num_neighbors=int(trial["num_neighbors"]),
    )

def trial_to_json(trial: Trial) -> dict[str, Any]:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in trial.items()}