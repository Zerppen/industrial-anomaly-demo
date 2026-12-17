"""Evaluate image detection, pixel localization, confusion matrices, and heatmaps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.visa_dataset import VisADataset
from src.engine.common import apply_overrides, build_model, checkpoint_path, load_config
from src.visualization.heatmap import save_heatmap


def _auc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    if np.unique(labels).size < 2:
        return None
    return float(roc_auc_score(labels, scores))


def _classification_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    predictions = (scores >= threshold).astype(np.uint8)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    return {
        "roc_auc": _auc(labels, scores),
        "average_precision": float(average_precision_score(labels, scores)) if labels.sum() else None,
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "threshold": float(threshold),
        "confusion_matrix": matrix.astype(int).tolist(),
    }


def _save_confusion_matrix(matrix: list[list[int]], title: str, destination: Path) -> None:
    figure, axis = plt.subplots(figsize=(4.5, 4))
    image = axis.imshow(np.asarray(matrix), cmap="Blues")
    axis.set_xticks((0, 1), labels=("Normal", "Anomaly"))
    axis.set_yticks((0, 1), labels=("Normal", "Anomaly"))
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    axis.set_title(title)
    for row in range(2):
        for column in range(2):
            axis.text(column, row, str(matrix[row][column]), ha="center", va="center")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _evaluate_category(
    config: dict[str, Any],
    category: str,
    device_override: str | None = None,
) -> dict[str, Any]:
    checkpoint = checkpoint_path(config, category)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}. Run the trainer first.")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    metadata = state.get("metadata", {})
    if metadata.get("category") != category:
        raise ValueError(f"Checkpoint category mismatch: expected {category}, got {metadata.get('category')}")
    expected_model = {
        "backbone": str(config["model"].get("backbone", "wide_resnet50_2")),
        "layers": list(config["model"].get("layers", ["layer2", "layer3"])),
        "num_neighbors": int(config["model"].get("num_neighbors", 9)),
    }
    mismatches = {
        key: (metadata.get(key), value)
        for key, value in expected_model.items()
        if metadata.get(key) != value
    }
    if mismatches:
        raise ValueError(
            f"Checkpoint settings differ from current config: {mismatches}. "
            "Retrain with the current configuration before evaluating."
        )

    model = build_model(config, device_override)
    model.set_memory_bank(state["memory_bank"])
    image_size = int(metadata.get("image_size", config["data"]["image_size"]))
    dataset = VisADataset(config["data"]["root"], category, "test", image_size)
    workers = int(config["runtime"].get("num_workers", 0))
    loader = DataLoader(
        dataset,
        batch_size=int(config["evaluation"].get("batch_size", 4)),
        shuffle=False,
        num_workers=workers,
        pin_memory=False,
        persistent_workers=workers > 0,
    )
    image_labels: list[np.ndarray] = []
    image_scores: list[np.ndarray] = []
    pixel_labels: list[np.ndarray] = []
    pixel_scores: list[np.ndarray] = []
    output_dir = Path(config["outputs"]["root"]) / "evaluations" / category
    heatmap_dir = output_dir / "heatmaps"
    max_visualizations = max(0, int(config["evaluation"].get("max_visualizations", 24)))
    target_visualizations_per_class = max_visualizations // 2
    saved_normal = 0
    saved_anomaly = 0
    metric_size = int(config["evaluation"].get("pixel_metric_size", 128))
    if metric_size < 1:
        raise ValueError("pixel_metric_size must be positive")

    for images, labels, masks, paths in tqdm(loader, desc=f"Evaluating {category}"):
        scores, maps = model.predict(images)
        resized_maps = F.interpolate(maps, size=(metric_size, metric_size), mode="bilinear", align_corners=False)
        resized_masks = F.interpolate(masks, size=(metric_size, metric_size), mode="nearest")
        image_labels.append(labels.numpy().astype(np.uint8))
        image_scores.append(scores.numpy().astype(np.float32))
        pixel_labels.append((resized_masks.numpy().reshape(-1) > 0.5).astype(np.uint8))
        pixel_scores.append(resized_maps.numpy().reshape(-1).astype(np.float32))

        for index, path in enumerate(paths):
            label = int(labels[index].item())
            can_save = (
                max_visualizations > 0
                and (
                    (label == 1 and saved_anomaly < target_visualizations_per_class)
                    or (label == 0 and saved_normal < max_visualizations - target_visualizations_per_class)
                )
            )
            if can_save:
                stem = Path(path).stem
                filename = f"{'anomaly' if label else 'normal'}_{stem}.png"
                save_heatmap(
                    images[index], maps[index], heatmap_dir / filename,
                    title=f"{category} / {'anomaly' if label else 'normal'}",
                    score=float(scores[index].item()),
                )
                if label:
                    saved_anomaly += 1
                else:
                    saved_normal += 1

    labels = np.concatenate(image_labels)
    scores = np.concatenate(image_scores)
    flat_pixel_labels = np.concatenate(pixel_labels)
    flat_pixel_scores = np.concatenate(pixel_scores)
    image_threshold = float(metadata["image_threshold"])
    pixel_threshold = float(metadata["pixel_threshold"])
    image_metrics = _classification_metrics(labels, scores, image_threshold)
    pixel_metrics = _classification_metrics(flat_pixel_labels, flat_pixel_scores, pixel_threshold)
    results: dict[str, Any] = {
        "category": category,
        "test_images": int(labels.size),
        "anomalous_images": int(labels.sum()),
        "pixel_metric_size": [metric_size, metric_size],
        "image_level": image_metrics,
        "pixel_level": pixel_metrics,
        "validation_threshold_selection": metadata.get("threshold_selection"),
        "visualizations_saved": saved_normal + saved_anomaly,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    _save_confusion_matrix(
        image_metrics["confusion_matrix"], "Image-level confusion matrix", output_dir / "confusion_image.png"
    )
    _save_confusion_matrix(
        pixel_metrics["confusion_matrix"], "Pixel-level confusion matrix", output_dir / "confusion_pixel.png"
    )
    print(json.dumps(results, indent=2))
    print(f"[{category}] outputs: {output_dir}")
    return results


def evaluate_category(
    config: dict[str, Any],
    category: str,
    device_override: str | None = None,
) -> dict[str, Any]:
    try:
        return _evaluate_category(config, category, device_override)
    except RuntimeError as error:
        configured_device = device_override or config["runtime"].get("device", "auto")
        mps_requested = configured_device == "mps" or (
            configured_device == "auto"
            and torch.backends.mps.is_available()
            and torch.backends.mps.is_built()
        )
        if not mps_requested or not config["runtime"].get("mps_fallback_to_cpu", True):
            raise
        print(f"[{category}] MPS operation failed ({error}); retrying evaluation on CPU.")
        try:
            torch.mps.empty_cache()
        except (AttributeError, RuntimeError):
            pass
        return _evaluate_category(config, category, "cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data", type=Path, help="VisA prepared root; overrides data.root")
    parser.add_argument("--category", default="all", help="VisA category or 'all'")
    parser.add_argument("--device", choices=("auto", "mps", "cpu", "cuda"))
    parser.add_argument("--batch-size", type=int, help="Images per evaluation batch")
    parser.add_argument("--workers", type=int, help="DataLoader worker processes; use 0 on macOS")
    args = parser.parse_args()
    config = apply_overrides(
        load_config(args.config),
        data_root=args.data,
        device=args.device,
        batch_size=args.batch_size,
        workers=args.workers,
    )
    if config["evaluation"]["batch_size"] < 1:
        parser.error("--batch-size must be positive")
    if config["runtime"]["num_workers"] < 0:
        parser.error("--workers must be zero or a positive integer")
    categories = config["data"]["categories"] if args.category == "all" else [args.category]
    unknown = set(categories) - set(config["data"]["categories"])
    if unknown:
        parser.error(f"Unknown category/categories: {', '.join(sorted(unknown))}")
    for category in categories:
        evaluate_category(config, category, args.device)


if __name__ == "__main__":
    main()
