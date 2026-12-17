"""PyTorch dataset for the prepared, official VisA 1-class directory layout."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF


class VisADataset(Dataset[tuple[torch.Tensor, int, torch.Tensor, str]]):
    """Load train normals or labeled validation/test images and binary masks."""

    def __init__(
        self,
        root: str | Path,
        category: str,
        split: str,
        image_size: int = 256,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be 'train', 'val', or 'test'")
        if image_size < 32:
            raise ValueError("image_size must be at least 32 pixels")
        self.root = Path(root)
        self.category = category
        self.split = split
        self.image_size = image_size
        self.mean = (0.485, 0.456, 0.406)
        self.std = (0.229, 0.224, 0.225)
        category_root = self.root / category
        self.samples: list[tuple[Path, int, Path | None]] = []

        if split == "train":
            image_paths = sorted((category_root / "train" / "good").glob("*"))
            self.samples.extend((path, 0, None) for path in image_paths if path.is_file())
        else:
            for label_name, label in (("good", 0), ("bad", 1)):
                image_paths = sorted((category_root / split / label_name).glob("*"))
                for path in image_paths:
                    if not path.is_file():
                        continue
                    mask_path = (
                        category_root / "ground_truth" / split / "bad" / f"{path.stem}.png"
                        if label == 1
                        else None
                    )
                    if label == 1 and (mask_path is None or not mask_path.is_file()):
                        raise FileNotFoundError(f"Missing ground-truth mask for {path}")
                    self.samples.append((path, label, mask_path))

        if not self.samples:
            raise FileNotFoundError(
                f"No {split} samples for {category} under {category_root}; "
                "run scripts/download_visa.sh first."
            )
        if split == "train" and any(label != 0 for _, label, _ in self.samples):
            raise ValueError("Training data must contain only normal images")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, torch.Tensor, str]:
        image_path, label, mask_path = self.samples[index]
        with Image.open(image_path) as source:
            image = source.convert("RGB").resize(
                (self.image_size, self.image_size), Image.Resampling.BILINEAR
            )
        image_tensor = TF.normalize(TF.to_tensor(image), self.mean, self.std)

        if mask_path is None:
            mask_tensor = torch.zeros((1, self.image_size, self.image_size), dtype=torch.float32)
        else:
            with Image.open(mask_path) as source_mask:
                mask = source_mask.convert("L").resize(
                    (self.image_size, self.image_size), Image.Resampling.NEAREST
                )
            mask_array = (np.asarray(mask) > 0).astype(np.float32)
            mask_tensor = torch.from_numpy(mask_array).unsqueeze(0)
        return image_tensor, label, mask_tensor, str(image_path)
