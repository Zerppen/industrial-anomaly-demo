"""Reorganize the official VisA release using Amazon's published 1-class split."""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


OFFICIAL_CATEGORIES = (
    "candle",
    "capsules",
    "cashew",
    "chewinggum",
    "fryum",
    "macaroni1",
    "macaroni2",
    "pcb1",
    "pcb2",
    "pcb3",
    "pcb4",
    "pipe_fryum",
)
EXPECTED_COLUMNS = {"object", "split", "label", "image", "mask"}


def binary_mask_array(mask: Image.Image) -> np.ndarray:
    """Convert VisA's multi-valued defect masks into a binary 0/255 mask."""
    array = np.asarray(mask.convert("L"))
    return np.where(array > 0, 255, 0).astype(np.uint8)


def _resolve_inside(root: Path, relative_path: str) -> Path:
    candidate = (root / relative_path).resolve()
    if not candidate.is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes the dataset root: {relative_path}")
    return candidate


def prepare_dataset(
    source_root: Path,
    split_file: Path,
    output_root: Path,
    categories: set[str] | None = None,
) -> int:
    """Copy split images/masks into train/good, test/good|bad layout."""
    source_root = source_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    copied = 0

    with split_file.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not EXPECTED_COLUMNS.issubset(reader.fieldnames):
            raise ValueError(
                f"Split CSV must include columns {sorted(EXPECTED_COLUMNS)}; "
                f"got {reader.fieldnames}"
            )
        for row in reader:
            category = row["object"].strip()
            if category not in OFFICIAL_CATEGORIES:
                raise ValueError(f"Unknown VisA category in split CSV: {category}")
            if categories and category not in categories:
                continue

            split = row["split"].strip().lower()
            if split not in {"train", "test"}:
                raise ValueError(f"Unsupported split {split!r} for {category}")
            label = row["label"].strip().lower()
            if label not in {"normal", "anomaly"}:
                raise ValueError(f"Unsupported label {label!r} for {category}")
            if split == "train" and label != "normal":
                raise ValueError("The official 1-class training split must be normal-only")

            image_src = _resolve_inside(source_root, row["image"].strip())
            if not image_src.is_file():
                raise FileNotFoundError(f"VisA image listed in split is missing: {image_src}")
            folder = "good" if label == "normal" else "bad"
            image_dst = output_root / category / split / folder / image_src.name
            image_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image_src, image_dst)

            if split == "test" and label == "anomaly":
                mask_rel = row["mask"].strip()
                if not mask_rel:
                    raise ValueError(f"Missing anomaly mask for {image_src}")
                mask_src = _resolve_inside(source_root, mask_rel)
                if not mask_src.is_file():
                    raise FileNotFoundError(f"VisA mask listed in split is missing: {mask_src}")
                mask_dst = output_root / category / "ground_truth" / "bad" / f"{image_src.stem}.png"
                mask_dst.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(binary_mask_array(Image.open(mask_src))).save(mask_dst)
            copied += 1

    if copied == 0:
        raise RuntimeError("No rows were copied. Check the split file and category filter.")
    return copied


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True, help="Extracted official VisA root")
    parser.add_argument("--split-file", type=Path, required=True, help="Official split_csv/1cls.csv")
    parser.add_argument("--output-root", type=Path, default=Path("datasets/visa/1cls"))
    parser.add_argument("--categories", nargs="+", choices=OFFICIAL_CATEGORIES)
    args = parser.parse_args()
    copied = prepare_dataset(
        args.source_root,
        args.split_file,
        args.output_root,
        set(args.categories) if args.categories else None,
    )
    print(f"Prepared {copied:,} image rows in {args.output_root}")


if __name__ == "__main__":
    main()
