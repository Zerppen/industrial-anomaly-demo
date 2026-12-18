"""Fit one PatchCore normal memory bank and calibrate thresholds on held-out normals."""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import tempfile
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import torch
from anomalib.models.components import KCenterGreedy
from sklearn.metrics import precision_recall_curve
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.visa_dataset import VisADataset
from src.engine.common import apply_overrides, build_model, checkpoint_path, load_config
from src.models.patchcore import PatchCore


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _fit_memory_bank(
    model: PatchCore,
    loader: DataLoader,
    capacity: int,
    seed: int,
    strategy: str = "random",
    candidate_size: int = 4096,
) -> tuple[int, int]:
    """Stream embeddings into a bounded random or Anomalib KCenter coreset.

    KCenter runs on a bounded CPU candidate pool, not the hundreds of thousands
    of patches in a whole VisA category. That keeps its iterative distance work
    feasible on a 24 GB unified-memory machine.
    """
    if strategy not in {"random", "kcenter"}:
        raise ValueError("coreset_strategy must be 'random' or 'kcenter'")
    if capacity < 1 or candidate_size < 1:
        raise ValueError("memory bank and candidate pool sizes must be positive")
    # K-center on a bounded random candidate pool bounds its iterative O(N*K)
    # distance cost; keep at most a quarter of that pool in the final bank.
    # Grow the pool when needed so absolute ``capacity`` stays reachable.
    if strategy == "kcenter":
        from src.memory_bank.kcenter_greedy import effective_candidate_size
        candidate_size = effective_candidate_size(capacity, candidate_size)
    reservoir_size = capacity if strategy == "random" else candidate_size
    target_size = capacity if strategy == "random" else min(capacity, max(1, candidate_size // 4))
    generator = torch.Generator(device="cpu").manual_seed(seed)
    selected_features: torch.Tensor | None = None
    selected_keys = torch.empty((0,), dtype=torch.float32)
    seen = 0
    for images, _, _, _ in tqdm(loader, desc="Extracting normal features", leave=False):
        features = model.collect_embeddings(images)
        keys = torch.rand(features.shape[0], generator=generator)
        candidates = features if selected_features is None else torch.cat((selected_features, features), dim=0)
        candidate_keys = torch.cat((selected_keys, keys), dim=0)
        if candidates.shape[0] > reservoir_size:
            selected_keys, indices = torch.topk(candidate_keys, k=reservoir_size, sorted=False)
            selected_features = candidates.index_select(0, indices)
        else:
            selected_features, selected_keys = candidates, candidate_keys
        seen += features.shape[0]
    if selected_features is None or selected_features.shape[0] == 0:
        raise RuntimeError("No normal feature patches were extracted")
    if strategy == "kcenter" and selected_features.shape[0] > target_size:
        ratio = target_size / selected_features.shape[0]
        selected_features = KCenterGreedy(
            embedding=selected_features,
            sampling_ratio=ratio,
        ).sample_coreset()
    model.set_memory_bank(selected_features)
    return seen, int(selected_features.shape[0])


def _threshold_stats(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    """Summarize binary operating-point quality for an annotated validation split."""
    predicted = scores >= threshold
    positive = labels == 1
    negative = ~positive
    tp = int(np.count_nonzero(predicted & positive))
    fp = int(np.count_nonzero(predicted & negative))
    fn = int(np.count_nonzero(~predicted & positive))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "false_positive_rate": float(fp / max(int(negative.sum()), 1)),
    }


def _select_threshold(
    labels: np.ndarray,
    scores: np.ndarray,
    strategy: str,
    target_recall: float,
) -> dict[str, float]:
    """Select an operating point on validation labels, never on the test set."""
    if not 0.0 < target_recall <= 1.0:
        raise ValueError("target_recall must be in (0, 1]")
    if not np.any(labels == 1) or not np.any(labels == 0):
        raise ValueError("Threshold tuning requires both normal and anomalous validation examples")
    if strategy == "target_recall":
        positive_scores = np.sort(scores[labels == 1])
        index = min(int(np.floor((1.0 - target_recall) * len(positive_scores))), len(positive_scores) - 1)
        threshold = float(positive_scores[index])
        return _threshold_stats(labels, scores, threshold)
    if strategy == "f1":
        precision, recall, thresholds = precision_recall_curve(labels, scores)
        f1_values = 2 * precision[:-1] * recall[:-1] / np.maximum(
            precision[:-1] + recall[:-1], 1e-12
        )
        best_f1 = np.max(f1_values)
        # On ties, prefer the higher threshold to reduce false alarms.
        best_index = np.flatnonzero(f1_values == best_f1)[-1]
        return _threshold_stats(labels, scores, float(thresholds[best_index]))
    raise ValueError("threshold strategy must be 'target_recall' or 'f1'")


def _tune_thresholds(
    model: PatchCore,
    loader: DataLoader,
    image_strategy: str,
    image_target_recall: float,
    pixel_strategy: str,
    pixel_target_recall: float,
) -> dict[str, dict[str, float]]:
    image_scores: list[np.ndarray] = []
    image_labels: list[np.ndarray] = []
    pixel_scores: list[np.ndarray] = []
    pixel_labels: list[np.ndarray] = []
    for images, labels, masks, _ in tqdm(loader, desc="Tuning on validation", leave=False):
        scores, maps = model.predict(images)
        image_scores.append(scores.numpy())
        image_labels.append(labels.numpy())
        pixel_scores.append(maps.numpy().reshape(-1))
        pixel_labels.append((masks.numpy().reshape(-1) > 0.5).astype(np.uint8))
    if not image_scores:
        raise RuntimeError("Validation split is empty")
    return {
        "image": _select_threshold(
            np.concatenate(image_labels), np.concatenate(image_scores), image_strategy, image_target_recall
        ),
        "pixel": _select_threshold(
            np.concatenate(pixel_labels), np.concatenate(pixel_scores), pixel_strategy, pixel_target_recall
        ),
    }

def _train_category(config: dict[str, Any], category: str, device_override: str | None) -> Path:
    data_config = config["data"]
    runtime = config["runtime"]
    training = config["training"]
    seed = int(config.get("seed", 42))
    epochs = int(training.get("epochs", 1))
    if epochs != 1:
        raise ValueError(
            "Anomalib PatchCore has no optimizer/epoch loop; training is one feature-bank pass. "
            "Set --epochs 1."
        )
    if int(training.get("batch_size", 4)) < 1:
        raise ValueError("batch_size must be positive")
    if int(runtime.get("num_workers", 0)) < 0:
        raise ValueError("workers must be zero or a positive integer")
    _seed_everything(seed)
    threads = int(runtime.get("cpu_threads", 4))
    if threads > 0:
        torch.set_num_threads(threads)

    # Use every official normal training image for the bank. Threshold tuning is
    # performed on a separately stratified, labeled validation partition.
    train_dataset = VisADataset(data_config["root"], category, "train", int(data_config["image_size"]))
    val_dataset = VisADataset(data_config["root"], category, "val", int(data_config["image_size"]))
    workers = int(runtime.get("num_workers", 0))
    batch_size = int(training.get("batch_size", 4))
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=False, num_workers=workers,
        pin_memory=False, persistent_workers=workers > 0,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=workers,
        pin_memory=False, persistent_workers=workers > 0,
    )
    model = build_model(config, device_override)
    patch_count, bank_size = _fit_memory_bank(
        model,
        train_loader,
        int(config["model"].get("memory_bank_size", 10000)),
        seed,
        str(config["model"].get("coreset_strategy", "random")),
        int(config["model"].get("coreset_candidate_size", 4096)),
    )
    threshold_metrics = _tune_thresholds(
        model,
        val_loader,
        str(training.get("image_threshold_strategy", "target_recall")),
        float(training.get("image_target_recall", 0.95)),
        str(training.get("pixel_threshold_strategy", "f1")),
        float(training.get("pixel_target_recall", 0.9)),
    )
    metadata: dict[str, Any] = {
        "category": category,
        "device_used": str(model.device),
        "model": "anomalib.models.Patchcore",
        "anomalib_version": version("anomalib"),
        "backbone": config["model"].get("backbone", "resnet18"),
        "layers": config["model"].get("layers", ["layer2", "layer3"]),
        "num_neighbors": int(config["model"].get("num_neighbors", 9)),
        "coreset_strategy": str(config["model"].get("coreset_strategy", "random")),
        "image_size": int(data_config["image_size"]),
        "memory_bank_size": bank_size,
        "normal_patches_seen": patch_count,
        "validation_images": len(val_dataset),
        "image_threshold": threshold_metrics["image"]["threshold"],
        "pixel_threshold": threshold_metrics["pixel"]["threshold"],
        "threshold_selection": {
            "image": threshold_metrics["image"],
            "pixel": threshold_metrics["pixel"],
            "validation_partition_seed": int(config.get("seed", 42)),
        },
        "seed": seed,
    }
    destination = checkpoint_path(config, category)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as handle:
        temporary_path = Path(handle.name)
    try:
        torch.save(model.checkpoint_state(metadata), temporary_path)
        os.replace(temporary_path, destination)
    finally:
        temporary_path.unlink(missing_ok=True)
    metadata_path = destination.with_name("training.json")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[{category}] memory bank={metadata['memory_bank_size']:,}, device={model.device}")
    print(
        f"[{category}] validation image recall={threshold_metrics['image']['recall']:.3f} "
        f"precision={threshold_metrics['image']['precision']:.3f}, "
        f"threshold={threshold_metrics['image']['threshold']:.5f}"
    )
    print(
        f"[{category}] validation pixel F1={threshold_metrics['pixel']['f1']:.3f} "
        f"precision={threshold_metrics['pixel']['precision']:.3f}, "
        f"recall={threshold_metrics['pixel']['recall']:.3f}, "
        f"threshold={threshold_metrics['pixel']['threshold']:.5f}"
    )
    print(f"[{category}] checkpoint: {destination}")
    return destination


def train_category(config: dict[str, Any], category: str, device_override: str | None = None) -> Path:
    try:
        return _train_category(config, category, device_override)
    except RuntimeError as error:
        configured_device = device_override or config["runtime"].get("device", "auto")
        mps_requested = configured_device == "mps" or (
            configured_device == "auto"
            and torch.backends.mps.is_available()
            and torch.backends.mps.is_built()
        )
        if not mps_requested or not config["runtime"].get("mps_fallback_to_cpu", True):
            raise
        print(f"[{category}] MPS operation failed ({error}); retrying this category on CPU.")
        try:
            torch.mps.empty_cache()
        except (AttributeError, RuntimeError):
            pass
        gc.collect()
        return _train_category(config, category, "cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data", type=Path, help="VisA prepared root; overrides data.root")
    parser.add_argument("--category", default="all", help="VisA category or 'all'")
    parser.add_argument("--device", choices=("auto", "mps", "cpu", "cuda"))
    parser.add_argument("--epochs", type=int, help="PatchCore uses exactly one feature-bank pass")
    parser.add_argument("--batch-size", type=int, help="Images per feature-extraction batch")
    parser.add_argument("--img-size", type=int, help="Input width and height in pixels")
    parser.add_argument("--workers", type=int, help="DataLoader worker processes; use 0 on macOS")
    parser.add_argument("--memory-bank-size", type=int, help="Maximum retained normal patch embeddings")
    parser.add_argument("--coreset-strategy", choices=("random", "kcenter"))
    parser.add_argument("--coreset-candidate-size", type=int, help="Bounded candidate pool for kcenter")
    parser.add_argument("--seed", type=int, help="Random seed for calibration split and patch sampling")
    args = parser.parse_args()
    config = apply_overrides(
        load_config(args.config),
        data_root=args.data,
        device=args.device,
        batch_size=args.batch_size,
        workers=args.workers,
        image_size=args.img_size,
        epochs=args.epochs,
        memory_bank_size=args.memory_bank_size,
        coreset_strategy=args.coreset_strategy,
        coreset_candidate_size=args.coreset_candidate_size,
        seed=args.seed,
    )
    if config["training"].get("epochs", 1) != 1:
        parser.error("PatchCore is non-gradient and uses one feature-bank pass; --epochs must be 1")
    if config["training"]["batch_size"] < 1:
        parser.error("--batch-size must be positive")
    if config["runtime"]["num_workers"] < 0:
        parser.error("--workers must be zero or a positive integer")
    if config["data"]["image_size"] < 32:
        parser.error("--img-size must be at least 32")
    if config["model"]["memory_bank_size"] < 1:
        parser.error("--memory-bank-size must be positive")
    if config["model"].get("coreset_strategy", "random") not in {"random", "kcenter"}:
        parser.error("coreset_strategy must be random or kcenter")
    if config["model"].get("coreset_candidate_size", 4096) < 2:
        parser.error("--coreset-candidate-size must be at least 2")
    categories = config["data"]["categories"] if args.category == "all" else [args.category]
    unknown = set(categories) - set(config["data"]["categories"])
    if unknown:
        parser.error(f"Unknown category/categories: {', '.join(sorted(unknown))}")
    for category in categories:
        train_category(config, category, args.device)


if __name__ == "__main__":
    main()
