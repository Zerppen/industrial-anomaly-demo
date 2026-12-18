"""Evaluate the selected best model on the held-out test set exactly once.

The test split never participates in threshold tuning or parameter search (that
uses the validation split). Re-running this script is blocked unless --force is
passed, to keep the final test number honest.

Usage:
  python scripts/evaluate.py --model artifacts/auto/visa-patchcore-auto/candle/best
  python scripts/evaluate.py --model .../candle/best --device cpu --force
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.visa_dataset import VisADataset
from src.engine.common import PROJECT_ROOT
from src.experiments import evaluator
from src.models.patchcore import PatchCore, resolve_device
from src.visualization.heatmap import save_heatmap

def _load_best(model_dir: Path) -> tuple[dict, dict]:
    checkpoint = model_dir / "patchcore.pt"
    config_path = model_dir / "config.yaml"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Best checkpoint not found: {checkpoint}")
    if not config_path.is_file():
        raise FileNotFoundError(f"Best config not found: {config_path}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    metadata = state.get("metadata", {})
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    for section in ("data", "outputs"):
        if section in config and "root" in config[section]:
            value = Path(config[section]["root"])
            config[section]["root"] = value if value.is_absolute() else PROJECT_ROOT / value
    return state, metadata, config

def _build_model(metadata: dict, config: dict, device_override: str | None):
    device = resolve_device(device_override or config["runtime"].get("device", "auto"))
    return PatchCore(
        device=device,
        pretrained=bool(config.get("search", {}).get("pretrained", True)),
        backbone=str(metadata["backbone"]),
        layers=tuple(metadata["layers"]),
        num_neighbors=int(metadata["num_neighbors"]),
    ), device

def evaluate(model_dir: Path, device_override: str | None = None,
             data_override: Path | None = None, force: bool = False,
             max_visualizations: int = 24) -> dict:
    state, metadata, config = _load_best(model_dir)
    category = metadata["category"]
    report_path = model_dir / "test_metrics.json"
    if report_path.is_file() and not force:
        raise SystemExit(
            f"Test already evaluated for {category}: {report_path}\n"
            "The held-out test set must be evaluated only once. Re-run with "
            "--force only if you intentionally want to overwrite it."
        )

    model, device = _build_model(metadata, config, device_override)
    model.set_memory_bank(state["memory_bank"])
    data_root = Path(data_override) if data_override else config["data"]["root"]
    if not data_root.is_absolute():
        data_root = PROJECT_ROOT / data_root
    image_size = int(metadata.get("image_size", config["data"]["image_size"]))
    dataset = VisADataset(data_root, category, "test", image_size)
    workers = int(config["runtime"].get("num_workers", 0))
    batch_size = int(config.get("evaluation", {}).get("batch_size", config.get("batch_size", 4)))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers,
                        pin_memory=False, persistent_workers=workers > 0)
    pixel_metric_size = int(config.get("evaluation", {}).get("pixel_metric_size", 128))

    result = evaluator.evaluate_split(
        model, loader,
        image_threshold=float(metadata["image_threshold"]),
        pixel_threshold=float(metadata["pixel_threshold"]),
        pixel_metric_size=pixel_metric_size,
    )
    # Drop heavy per-sample tensors before serializing; render heatmaps first.
    samples = result.pop("samples")
    result["category"] = category
    result["model"] = metadata.get("model")
    result["checkpoint"] = str(model_dir / "patchcore.pt")
    result["selection"] = metadata.get("selection")

    heatmap_dir = model_dir / "test_heatmaps"
    saved = 0
    if max_visualizations > 0:
        per_class = max(1, max_visualizations // 2)
        counts = {0: 0, 1: 0}
        for sample in samples:
            label = sample["label"]
            if counts[label] >= per_class:
                continue
            stem = Path(sample["path"]).stem
            filename = f"{'anomaly' if label else 'normal'}_{stem}.png"
            save_heatmap(sample["image"], sample["map"], heatmap_dir / filename,
                         title=f"{category} / {'anomaly' if label else 'normal'}",
                         score=sample["score"])
            counts[label] += 1
            saved += 1
    result["visualizations_saved"] = saved

    model_dir.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    evaluator.save_confusion_matrix(result["image"]["confusion_matrix"],
                                    f"{category} image-level (test)", model_dir / "test_confusion_image.png")
    evaluator.save_confusion_matrix(result["pixel"]["confusion_matrix"],
                                    f"{category} pixel-level (test)", model_dir / "test_confusion_pixel.png")
    print(json.dumps(result, indent=2, default=str))
    print(f"[{category}] test report: {report_path}")
    return result

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True,
                        help="Path to the best/ directory produced by auto_train.py")
    parser.add_argument("--device", choices=("auto", "mps", "cpu", "cuda"))
    parser.add_argument("--data", type=Path, help="VisA prepared root; overrides data.root")
    parser.add_argument("--max-visualizations", type=int, default=24)
    parser.add_argument("--force", action="store_true",
                        help="Overwrite an existing test report (test should normally run once)")
    args = parser.parse_args()
    try:
        evaluate(args.model, args.device, args.data, args.force, args.max_visualizations)
    except RuntimeError as error:
        configured = args.device or "auto"
        mps_requested = configured in ("auto", "mps") and (
            torch.backends.mps.is_available() and torch.backends.mps.is_built())
        if not mps_requested:
            raise
        print(f"MPS failed ({error}); retrying test evaluation on CPU.")
        try:
            torch.mps.empty_cache()
        except Exception:
            pass
        evaluate(args.model, "cpu", args.data, args.force, args.max_visualizations)

if __name__ == "__main__":
    main()