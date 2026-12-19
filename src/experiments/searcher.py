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

# Every axis a trial can carry. ``memory_bank_size`` (absolute int, or None) takes
# precedence over ``coreset_sampling_ratio`` when building a bank; an absolute
# size keeps memory predictable across image sizes (e.g. 256 vs 384).
_DEFAULTS: dict[str, Any] = {
    "backbone": "wide_resnet50_2",
    "layers": ("layer2", "layer3"),
    "image_size": 256,
    "pretrained": True,
    "coreset_sampling": "random",
    "coreset_sampling_ratio": 0.1,
    "memory_bank_size": None,
    "coreset_candidate_size": 40000,
    "num_neighbors": 9,
}


def _as_list(value: Any) -> list:
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _cartesian(axes: dict[str, list]) -> list[Trial]:
    keys = list(axes.keys())
    return [dict(zip(keys, combo)) for combo in itertools.product(*[axes[k] for k in keys])]


def _dedupe(trials: list[Trial]) -> list[Trial]:
    seen: set[str] = set()
    unique: list[Trial] = []
    for trial in trials:
        key = json.dumps(trial, sort_keys=True, default=str)
        if key not in seen:
            seen.add(key)
            unique.append(trial)
    return unique


def expand_grid(search: dict[str, Any]) -> list[Trial]:
    """Full cartesian product over a search config (backward-compatible mode)."""
    axes: dict[str, list] = {}
    for key, default in _DEFAULTS.items():
        values = _as_list(search[key]) if key in search else [default]
        if key == "layers":
            values = [tuple(v) for v in values]
        axes[key] = values
    return _dedupe(_cartesian(axes))


def expand_round(round_spec: dict[str, Any], winner: Trial | None = None) -> list[Trial]:
    """Trials for one search round. Axes present in round_spec are swept; all
    others are pinned to the previous round's winner (or the defaults for R1)."""
    axes: dict[str, list] = {}
    for key, default in _DEFAULTS.items():
        if key in round_spec:
            values = _as_list(round_spec[key])
        elif winner is not None and key in winner:
            values = [winner[key]]
        else:
            values = [default]
        if key == "layers":
            values = [tuple(v) for v in values]
        axes[key] = values
    return _dedupe(_cartesian(axes))


def trial_capacity(trial: Trial, total_patches: int) -> int:
    """Absolute bank size if configured, else ratio x total cached patches."""
    if trial.get("memory_bank_size") is not None:
        return int(trial["memory_bank_size"])
    return max(1, round(float(trial["coreset_sampling_ratio"]) * int(total_patches)))

def _hash(obj: Any) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:12]

def feature_key(trial: Trial) -> str:
    return _hash({
        "backbone": trial["backbone"], "image_size": trial["image_size"],
        "layers": list(trial["layers"]), "pretrained": trial["pretrained"],
    })

def bank_key(trial: Trial, seed: int) -> str:
    from src.memory_bank.kcenter_greedy import effective_candidate_size

    configured_candidate = int(trial["coreset_candidate_size"])
    # For absolute-size kcenter banks, key on the effective pool (auto-grown to
    # 4x capacity) so two configs that resolve to the same construction share a
    # bank artifact instead of rebuilding identical coresets.
    if (
        trial.get("coreset_sampling") == "kcenter"
        and trial.get("memory_bank_size") is not None
    ):
        candidate = effective_candidate_size(int(trial["memory_bank_size"]), configured_candidate)
    else:
        candidate = configured_candidate
    spec: dict[str, Any] = {
        "feature": feature_key(trial),
        "coreset_sampling": trial["coreset_sampling"],
        "coreset_candidate_size": candidate,
        "seed": int(seed),
    }
    if trial.get("memory_bank_size") is not None:
        spec["memory_bank_size"] = int(trial["memory_bank_size"])
    else:
        spec["coreset_sampling_ratio"] = trial["coreset_sampling_ratio"]
    return _hash(spec)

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
        coreset_sampling_ratio=float(trial.get("coreset_sampling_ratio", 0.1)),
    )

def trial_to_json(trial: Trial) -> dict[str, Any]:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in trial.items()}