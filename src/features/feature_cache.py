"""Persist PatchCore patch embeddings so parameter search skips backbone re-runs.

A cache entry is keyed by (category, backbone, image_size, layers, pretrained,
split). Each entry stores the full patch stream as a list of ``.npy`` shards
plus a ``manifest.json`` that records shape, dtype, the parameter set, and a
fingerprint of the input sample paths. If the dataset contents change the
fingerprint mismatches and the cache is treated as stale so features are
re-extracted.

The shards are read back as memory-mapped arrays, so downstream coreset sampling
streams the features instead of materializing the whole set in RAM.

Note: this caches *extracted patch embeddings*, not ImageNet backbone weight
files. Backbone weights stay in the torch/timm/HF hub cache; warm them with a
prefetch step before offline runs.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.models.patchcore import PatchCore

MANIFEST_NAME = "manifest.json"
PART_PREFIX = "part_"
PART_SUFFIX = ".npy"
# Flush a shard once this many patch rows have accumulated, bounding peak RAM.
DEFAULT_FLUSH_ROWS = 50_000

def feature_cache_root(outputs_root: str | Path) -> Path:
    return Path(outputs_root) / "feature_cache"

def _params(
    category: str,
    backbone: str,
    image_size: int,
    layers: tuple[str, ...] | list[str],
    split: str,
    pretrained: bool = True,
) -> dict[str, Any]:
    return {
        "category": category,
        "backbone": backbone,
        "image_size": int(image_size),
        "layers": list(layers),
        "pretrained": bool(pretrained),
        "split": split,
    }

def cache_key(params: dict[str, Any]) -> str:
    payload = json.dumps(params, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]

def cache_dir(
    outputs_root: str | Path,
    category: str,
    backbone: str,
    image_size: int,
    layers: tuple[str, ...] | list[str],
    split: str,
    pretrained: bool = True,
) -> Path:
    params = _params(category, backbone, image_size, layers, split, pretrained)
    return feature_cache_root(outputs_root) / category / cache_key(params)

def paths_fingerprint(image_paths: list[str]) -> str:
    """Hash the sorted sample path list so a cache invalidates on data change."""
    digest = hashlib.sha1()
    for path in sorted(image_paths):
        digest.update(path.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()

def _write_part(directory: Path, index: int, array: np.ndarray) -> str:
    name = f"{PART_PREFIX}{index:05d}{PART_SUFFIX}"
    np.save(directory / name, array.astype(np.float32, copy=False))
    return name

def extract_features(
    model: PatchCore,
    loader: DataLoader,
    destination: Path,
    fingerprint: str,
    flush_rows: int = DEFAULT_FLUSH_ROWS,
) -> dict[str, Any]:
    """Run the model's training feature pass once and persist all patch vectors.

    Returns the written manifest. Re-running on an existing destination is
    safe: stale shards are removed first.
    """
    if flush_rows < 1:
        raise ValueError("flush_rows must be positive")
    destination.mkdir(parents=True, exist_ok=True)
    for stale in destination.glob(f"{PART_PREFIX}*{PART_SUFFIX}"):
        stale.unlink()

    parts: list[str] = []
    buffer: list[np.ndarray] = []
    buffered_rows = 0
    dim: int | None = None
    total_rows = 0
    part_index = 0

    def flush() -> None:
        nonlocal part_index, buffer, buffered_rows
        if not buffer:
            return
        stacked = np.concatenate(buffer, axis=0)
        parts.append(_write_part(destination, part_index, stacked))
        part_index += 1
        buffer = []
        buffered_rows = 0

    for images, _, _, _ in loader:
        embeddings = model.collect_embeddings(images).numpy()
        if embeddings.ndim != 2 or embeddings.shape[0] == 0:
            continue
        if dim is None:
            dim = int(embeddings.shape[1])
        buffer.append(embeddings)
        buffered_rows += int(embeddings.shape[0])
        total_rows += int(embeddings.shape[0])
        if buffered_rows >= flush_rows:
            flush()
    flush()

    if dim is None or total_rows == 0:
        raise RuntimeError("No patch features were extracted; check the data loader")
    manifest: dict[str, Any] = {
        "format_version": 1,
        "count": total_rows,
        "dim": dim,
        "dtype": "float32",
        "parts": parts,
        "fingerprint": fingerprint,
    }
    (destination / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest

def load_manifest(directory: Path) -> dict[str, Any] | None:
    manifest_path = directory / MANIFEST_NAME
    if not manifest_path.is_file():
        return None
    with manifest_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)

def is_valid(directory: Path, expected_fingerprint: str) -> bool:
    manifest = load_manifest(directory)
    if manifest is None or not manifest.get("parts"):
        return False
    if manifest.get("fingerprint") != expected_fingerprint:
        return False
    return all((directory / part).is_file() for part in manifest["parts"])

def iter_arrays(directory: Path) -> Iterator[np.ndarray]:
    """Yield each cached shard as a read-only memory-mapped [N, C] array."""
    manifest = load_manifest(directory)
    if manifest is None:
        raise FileNotFoundError(f"No feature cache manifest under {directory}")
    if not manifest.get("parts"):
        raise RuntimeError(f"Feature cache at {directory} has no parts")
    for part in manifest["parts"]:
        array = np.load(directory / part, mmap_mode="r")
        if array.ndim != 2:
            raise RuntimeError(f"Cached part {part} is not a 2-D array")
        yield array

def total_count(directory: Path) -> int:
    manifest = load_manifest(directory)
    if manifest is None:
        raise FileNotFoundError(f"No feature cache manifest under {directory}")
    return int(manifest["count"])

__all__ = [
    "DEFAULT_FLUSH_ROWS",
    "cache_dir",
    "cache_key",
    "extract_features",
    "feature_cache_root",
    "is_valid",
    "iter_arrays",
    "load_manifest",
    "paths_fingerprint",
    "total_count",
]