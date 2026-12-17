"""Save publication-friendly anomaly heatmaps without requiring a display server."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


_MEAN = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
_STD = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)


def denormalize_image(image: torch.Tensor) -> np.ndarray:
    """Convert a normalized CHW image tensor to a clipped RGB uint8 array."""
    image = image.detach().cpu().float()
    image = (image * _STD + _MEAN).clamp(0, 1)
    return (image.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)


def save_heatmap(
    image: torch.Tensor,
    anomaly_map: torch.Tensor,
    output_path: str | Path,
    title: str | None = None,
    score: float | None = None,
) -> Path:
    """Write original, heatmap, and overlay panels to a PNG file."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    rgb = denormalize_image(image)
    heatmap = anomaly_map.detach().cpu().squeeze().float().numpy()
    heading = title or destination.stem
    if score is not None:
        heading = f"{heading} | anomaly score: {score:.4f}"

    figure, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    axes[0].imshow(rgb)
    axes[0].set_title("Input")
    axes[1].imshow(heatmap, cmap="magma")
    axes[1].set_title("Anomaly heatmap")
    axes[2].imshow(rgb)
    axes[2].imshow(heatmap, cmap="magma", alpha=0.48)
    heatmap_handle = axes[2].imshow(heatmap, cmap="magma", alpha=0.0)
    axes[2].set_title("Overlay")
    figure.colorbar(heatmap_handle, ax=axes[2], fraction=0.046, pad=0.04)
    for axis in axes:
        axis.axis("off")
    figure.suptitle(heading)
    figure.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return destination
