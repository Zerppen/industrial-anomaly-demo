"""Score the labeled validation set once per scoring combo and cache the arrays.

Cached scores let threshold strategy / target_recall / max_fpr changes be
recomputed offline without re-running the model or rebuilding any bank.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch.nn.functional as F
from torch.utils.data import DataLoader

SCORES_FILE = "val_scores.npz"
SCORES_META = "val_scores_meta.json"

def score_validation_set(model, loader: DataLoader, pixel_metric_size: int = 128) -> dict[str, np.ndarray]:
    if pixel_metric_size < 1:
        raise ValueError("pixel_metric_size must be positive")
    image_labels, image_scores, pixel_labels, pixel_scores = [], [], [], []
    for images, labels, masks, _ in loader:
        scores, maps = model.predict(images)
        image_labels.append(labels.numpy().astype(np.uint8))
        image_scores.append(scores.numpy().astype(np.float32))
        resized_maps = F.interpolate(maps, size=(pixel_metric_size, pixel_metric_size),
                                     mode="bilinear", align_corners=False)
        resized_masks = F.interpolate(masks, size=(pixel_metric_size, pixel_metric_size), mode="nearest")
        pixel_labels.append((resized_masks.numpy().reshape(-1) > 0.5).astype(np.uint8))
        pixel_scores.append(resized_maps.numpy().reshape(-1).astype(np.float32))
    return {
        "image_labels": np.concatenate(image_labels),
        "image_scores": np.concatenate(image_scores),
        "pixel_labels": np.concatenate(pixel_labels),
        "pixel_scores": np.concatenate(pixel_scores),
    }

def save_scores(directory: Path, scores: dict[str, np.ndarray], meta: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(directory / SCORES_FILE, **scores)
    (directory / SCORES_META).write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")

def load_scores(directory: Path, expected_meta: dict | None = None) -> dict[str, np.ndarray] | None:
    scores_path = directory / SCORES_FILE
    meta_path = directory / SCORES_META
    if not scores_path.is_file() or not meta_path.is_file():
        return None
    if expected_meta is not None:
        stored = json.loads(meta_path.read_text(encoding="utf-8"))
        if stored != expected_meta:
            return None
    data = np.load(scores_path)
    return {k: data[k] for k in ("image_labels", "image_scores", "pixel_labels", "pixel_scores")}


def collect_split_scores(model, loader: DataLoader, pixel_metric_size: int = 128) -> dict:
    """One pass over a labeled split: return flat metrics arrays + per-sample rows.

    The per-sample rows let the caller render heatmaps without re-running the
    model, so the held-out test set is touched exactly once.
    """
    if pixel_metric_size < 1:
        raise ValueError("pixel_metric_size must be positive")
    image_labels: list[np.ndarray] = []
    image_scores: list[np.ndarray] = []
    pixel_labels: list[np.ndarray] = []
    pixel_scores: list[np.ndarray] = []
    samples: list[dict] = []
    for images, labels, masks, paths in loader:
        scores, maps = model.predict(images)
        image_labels.append(labels.numpy().astype(np.uint8))
        image_scores.append(scores.numpy().astype(np.float32))
        resized_maps = F.interpolate(maps, size=(pixel_metric_size, pixel_metric_size),
                                     mode="bilinear", align_corners=False)
        resized_masks = F.interpolate(masks, size=(pixel_metric_size, pixel_metric_size), mode="nearest")
        pixel_labels.append((resized_masks.numpy().reshape(-1) > 0.5).astype(np.uint8))
        pixel_scores.append(resized_maps.numpy().reshape(-1).astype(np.float32))
        for index, path in enumerate(paths):
            samples.append({
                "image": images[index], "label": int(labels[index].item()),
                "score": float(scores[index].item()), "map": maps[index], "path": str(path),
            })
    return {
        "image_labels": np.concatenate(image_labels),
        "image_scores": np.concatenate(image_scores),
        "pixel_labels": np.concatenate(pixel_labels),
        "pixel_scores": np.concatenate(pixel_scores),
        "samples": samples,
    }


def evaluate_split(model, loader: DataLoader, image_threshold: float,
                   pixel_threshold: float, pixel_metric_size: int = 128) -> dict:
    """Score a split once and compute image/pixel metrics at the given thresholds."""
    from src.experiments.metrics import classification_metrics
    data = collect_split_scores(model, loader, pixel_metric_size)
    return {
        "image": classification_metrics(data["image_labels"], data["image_scores"], image_threshold),
        "pixel": classification_metrics(data["pixel_labels"], data["pixel_scores"], pixel_threshold),
        "image_threshold": float(image_threshold),
        "pixel_threshold": float(pixel_threshold),
        "test_images": int(data["image_labels"].size),
        "anomalous_images": int(data["image_labels"].sum()),
        "pixel_metric_size": [pixel_metric_size, pixel_metric_size],
        "samples": data["samples"],
    }


def save_confusion_matrix(matrix: list[list[int]], title: str, destination: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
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