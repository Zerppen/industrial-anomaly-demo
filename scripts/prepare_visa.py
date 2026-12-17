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
    validation_fraction: float = 0.2,
    seed: int = 42,
) -> int:
    """Create train/val/test data; carve validation from official test rows by class."""
    if not 0.0 < validation_fraction < 0.5:
        raise ValueError("validation_fraction must be in (0, 0.5)")
    source_root = source_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    with split_file.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not EXPECTED_COLUMNS.issubset(reader.fieldnames):
            raise ValueError(
                f"Split CSV must include columns {sorted(EXPECTED_COLUMNS)}; "
                f"got {reader.fieldnames}"
            )
        rows = list(reader)

    selected_categories = categories or set(OFFICIAL_CATEGORIES)
    # Each category and label gets its own seeded partition so both normal and
    # anomalous validation examples are present and test membership is repeatable.
    validation_keys: set[tuple[str, str]] = set()
    for category_index, category in enumerate(OFFICIAL_CATEGORIES):
        if category not in selected_categories:
            continue
        for label_index, label in enumerate(("normal", "anomaly")):
            eligible = [
                row for row in rows
                if row["object"].strip() == category
                and row["split"].strip().lower() == "test"
                and row["label"].strip().lower() == label
            ]
            if not eligible:
                raise ValueError(f"Official test split has no {label} images for {category}")
            count = min(len(eligible) - 1, max(1, round(len(eligible) * validation_fraction)))
            rng = np.random.default_rng(seed + category_index * 100 + label_index)
            chosen = rng.choice(len(eligible), size=count, replace=False)
            validation_keys.update(
                (category, eligible[int(index)]["image"].strip()) for index in chosen
            )

    # Rebuild selected categories so reruns cannot leave stale files from an
    # earlier validation fraction or split layout.
    for category in selected_categories:
        category_dir = output_root / category
        if category_dir.exists():
            shutil.rmtree(category_dir)

    copied = 0
    for row in rows:
        category = row["object"].strip()
        if category not in OFFICIAL_CATEGORIES:
            raise ValueError(f"Unknown VisA category in split CSV: {category}")
        if category not in selected_categories:
            continue

        official_split = row["split"].strip().lower()
        if official_split not in {"train", "test"}:
            raise ValueError(f"Unsupported split {official_split!r} for {category}")
        label = row["label"].strip().lower()
        if label not in {"normal", "anomaly"}:
            raise ValueError(f"Unsupported label {label!r} for {category}")
        if official_split == "train" and label != "normal":
            raise ValueError("The official 1-class training split must be normal-only")
        split = (
            "train" if official_split == "train"
            else "val" if (category, row["image"].strip()) in validation_keys
            else "test"
        )

        image_src = _resolve_inside(source_root, row["image"].strip())
        if not image_src.is_file():
            raise FileNotFoundError(f"VisA image listed in split is missing: {image_src}")
        folder = "good" if label == "normal" else "bad"
        image_dst = output_root / category / split / folder / image_src.name
        image_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image_src, image_dst)

        if split in {"val", "test"} and label == "anomaly":
            mask_rel = row["mask"].strip()
            if not mask_rel:
                raise ValueError(f"Missing anomaly mask for {image_src}")
            mask_src = _resolve_inside(source_root, mask_rel)
            if not mask_src.is_file():
                raise FileNotFoundError(f"VisA mask listed in split is missing: {mask_src}")
            mask_dst = (
                output_root / category / "ground_truth" / split / "bad"
                / f"{image_src.stem}.png"
            )
            mask_dst.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(mask_src) as source_mask:
                Image.fromarray(binary_mask_array(source_mask)).save(mask_dst)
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
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    copied = prepare_dataset(
        args.source_root,
        args.split_file,
        args.output_root,
        set(args.categories) if args.categories else None,
        args.validation_fraction,
        args.seed,
    )
    print(f"Prepared {copied:,} image rows in {args.output_root}")


if __name__ == "__main__":
    main()
