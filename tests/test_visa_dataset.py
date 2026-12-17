from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data.visa_dataset import VisADataset


def _write_rgb(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (40, 32), color).save(path)


def test_visa_dataset_returns_normalized_images_and_masks(tmp_path: Path) -> None:
    category_root = tmp_path / "candle"
    _write_rgb(category_root / "train" / "good" / "normal.png", (120, 80, 40))
    _write_rgb(category_root / "test" / "good" / "ok.png", (20, 40, 60))
    _write_rgb(category_root / "test" / "bad" / "defect.png", (200, 30, 30))
    mask = np.zeros((32, 40), dtype=np.uint8)
    mask[8:24, 10:30] = 255
    mask_dir = category_root / "ground_truth" / "test" / "bad"
    mask_dir.mkdir(parents=True)
    Image.fromarray(mask).save(mask_dir / "defect.png")

    train = VisADataset(tmp_path, "candle", "train", image_size=64)
    test = VisADataset(tmp_path, "candle", "test", image_size=64)
    image, label, train_mask, path = train[0]
    assert image.shape == (3, 64, 64)
    assert label == 0
    assert torch.count_nonzero(train_mask) == 0
    assert path.endswith("normal.png")

    anomaly_index = next(i for i, (_, target, _) in enumerate(test.samples) if target == 1)
    _, label, anomaly_mask, _ = test[anomaly_index]
    assert label == 1
    assert anomaly_mask.shape == (1, 64, 64)
    assert set(torch.unique(anomaly_mask).tolist()) == {0.0, 1.0}
