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
from torch.utils.data import DataLoader, random_split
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


def _fit_memory_bank(model: PatchCore, loader: DataLoader, capacity: int, seed: int) -> int:
    """Stream Anomalib PatchCore embeddings into a bounded uniform coreset."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    selected_features: torch.Tensor | None = None
    selected_keys = torch.empty((0,), dtype=torch.float32)
    seen = 0
    for images, _, _, _ in tqdm(loader, desc="Extracting normal features", leave=False):
        features = model.collect_embeddings(images)
        keys = torch.rand(features.shape[0], generator=generator)
        candidates = features if selected_features is None else torch.cat((selected_features, features), dim=0)
        candidate_keys = torch.cat((selected_keys, keys), dim=0)
        if candidates.shape[0] > capacity:
            selected_keys, indices = torch.topk(candidate_keys, k=capacity, sorted=False)
            selected_features = candidates.index_select(0, indices)
        else:
            selected_features, selected_keys = candidates, candidate_keys
        seen += features.shape[0]
    if selected_features is None or selected_features.shape[0] == 0:
        raise RuntimeError("No normal feature patches were extracted")
    model.set_memory_bank(selected_features)
    return seen


def _calibrate_thresholds(
    model: PatchCore,
    loader: DataLoader,
    image_quantile: float,
    pixel_quantile: float,
) -> tuple[float, float]:
    image_scores: list[np.ndarray] = []
    normal_pixel_scores: list[np.ndarray] = []
    for images, _, _, _ in tqdm(loader, desc="Calibrating on held-out normals", leave=False):
        scores, maps = model.predict(images)
        image_scores.append(scores.numpy())
        normal_pixel_scores.append(maps.numpy().reshape(-1))
    if not image_scores:
        raise RuntimeError("Calibration split is empty")
    image_threshold = float(np.quantile(np.concatenate(image_scores), image_quantile))
    pixel_threshold = float(np.quantile(np.concatenate(normal_pixel_scores), pixel_quantile))
    return image_threshold, pixel_threshold

"""PatchCore 的“训练”与分类网络的训练不同。它不会用缺陷标签反复更新权重，而是：

用 ImageNet 预训练的 backbone 提取正常训练图像的 patch 特征；
从这些特征中建立有界 Memory Bank；
检测时比较新图像 patch 与库中最近特征的距离，距离越大越异常。
因此，重复多轮不会像梯度训练那样逐步优化参数；当前实现采用一次遍历建库。项目里的 epochs: 1 表示这个流程的一次特征库构建，不表示训练了一个 epoch 后选出“最佳权重”。

怎么判断模型好不好？ PatchCore 没有“最佳 epoch”的选择过程。应在独立验证集上比较不同设置，例如 backbone、Memory Bank 大小、patch 采样和图像分辨率，并根据图像级及像素级指标选择配置。当前留出的正常样本用于校准阈值，不足以评估缺陷检测能力；完整评估需要带缺陷标签和掩码的验证数据。测试集应留到最终评估，不能用于调参。

也就是说，checkpoint 保存的是已建好的特征库和校准阈值，不是按 epoch 挑出的最优神经网络权重。
https://anomalib.readthedocs.io/en/stable/markdown/guides/reference/models/image/patchcore.html

"""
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

    dataset = VisADataset(data_config["root"], category, "train", int(data_config["image_size"]))
    fraction = float(training.get("calibration_fraction", 0.1))
    if not 0.0 < fraction < 0.5 or len(dataset) < 2:
        raise ValueError("Training requires >=2 images and calibration_fraction in (0, 0.5)")
    calibration_count = min(len(dataset) - 1, max(1, round(len(dataset) * fraction)))
    bank_count = len(dataset) - calibration_count
    bank_data, calibration_data = random_split(
        dataset,
        [bank_count, calibration_count],
        generator=torch.Generator().manual_seed(seed),
    )
    workers = int(runtime.get("num_workers", 0))
    batch_size = int(training.get("batch_size", 4))
    bank_loader = DataLoader(
        bank_data, batch_size=batch_size, shuffle=False, num_workers=workers,
        pin_memory=False, persistent_workers=workers > 0,
    )
    calibration_loader = DataLoader(
        calibration_data, batch_size=batch_size, shuffle=False, num_workers=workers,
        pin_memory=False, persistent_workers=workers > 0,
    )
    model = build_model(config, device_override)
    patch_count = _fit_memory_bank(
        model,
        bank_loader,
        int(config["model"].get("memory_bank_size", 10000)),
        seed,
    )
    image_threshold, pixel_threshold = _calibrate_thresholds(
        model,
        calibration_loader,
        float(training.get("image_threshold_quantile", 0.99)),
        float(training.get("pixel_threshold_quantile", 0.995)),
    )
    metadata: dict[str, Any] = {
        "category": category,
        "device_used": str(model.device),
        "model": "anomalib.models.Patchcore",
        "anomalib_version": version("anomalib"),
        "backbone": config["model"].get("backbone", "resnet18"),
        "layers": config["model"].get("layers", ["layer2", "layer3"]),
        "image_size": int(data_config["image_size"]),
        "memory_bank_size": int(model.memory_bank.shape[0]),
        "normal_patches_seen": patch_count,
        "image_threshold": image_threshold,
        "pixel_threshold": pixel_threshold,
        "image_threshold_quantile": float(training.get("image_threshold_quantile", 0.99)),
        "pixel_threshold_quantile": float(training.get("pixel_threshold_quantile", 0.995)),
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
    print(f"[{category}] image threshold={image_threshold:.6f}, pixel threshold={pixel_threshold:.6f}")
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
    categories = config["data"]["categories"] if args.category == "all" else [args.category]
    unknown = set(categories) - set(config["data"]["categories"])
    if unknown:
        parser.error(f"Unknown category/categories: {', '.join(sorted(unknown))}")
    for category in categories:
        train_category(config, category, args.device)


if __name__ == "__main__":
    main()
