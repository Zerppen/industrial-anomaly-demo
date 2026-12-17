import csv
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.prepare_visa import binary_mask_array, prepare_dataset
from src.data.visa_dataset import VisADataset
from src.engine.trainer import _select_threshold


def test_binary_mask_array_collapses_nonzero_defect_ids() -> None:
    source = Image.fromarray(np.array([[0, 1, 3], [0, 17, 255]], dtype=np.uint8))
    result = binary_mask_array(source)
    assert result.dtype == np.uint8
    assert result.tolist() == [[0, 255, 255], [0, 255, 255]]


def test_prepare_dataset_builds_official_one_class_layout(tmp_path: Path) -> None:
    source = tmp_path / "official"
    output = tmp_path / "prepared"
    rows = []
    for index in range(10):
        train_normal_rel = f"candle/Data/Images/Normal/{index:04}.JPG"
        test_normal_rel = f"candle/Data/Images/Normal/{index + 10:04}.JPG"
        anomaly_rel = f"candle/Data/Images/Anomaly/{index:03}.JPG"
        mask_rel = f"candle/Data/Masks/Anomaly/{index:03}.png"
        paths = [source / train_normal_rel, source / test_normal_rel, source / anomaly_rel, source / mask_rel]
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
        for path in paths[:2]:
            Image.new("RGB", (12, 12), (100, 100, 100)).save(path)
        anomaly_path, mask_path = source / anomaly_rel, source / mask_rel
        Image.new("RGB", (12, 12), (200, 30, 30)).save(anomaly_path)
        Image.fromarray(np.array([[0, 1], [7, 0]], dtype=np.uint8)).save(mask_path)
        rows.extend([
            ("candle", "train", "normal", train_normal_rel, ""),
            ("candle", "test", "normal", test_normal_rel, ""),
            ("candle", "test", "anomaly", anomaly_rel, mask_rel),
        ])

    split_file = tmp_path / "1cls.csv"
    with split_file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("object", "split", "label", "image", "mask"))
        writer.writerows(rows)

    assert prepare_dataset(source, split_file, output, {"candle"}, validation_fraction=0.2, seed=3) == 30
    assert len(list((output / "candle/train/good").glob("*"))) == 10
    assert len(list((output / "candle/val/good").glob("*"))) == 2
    assert len(list((output / "candle/val/bad").glob("*"))) == 2
    assert len(list((output / "candle/test/bad").glob("*"))) == 8
    mask_path = next((output / "candle/ground_truth/val/bad").glob("*.png"))
    prepared_mask = np.asarray(Image.open(mask_path))
    assert prepared_mask.tolist() == [[0, 255], [255, 0]]

    validation = VisADataset(output, "candle", "val", image_size=32)
    assert len(validation) == 4
    assert {label for _, label, _ in validation.samples} == {0, 1}


def test_target_recall_threshold_uses_validation_labels() -> None:
    labels = np.array([0, 0, 0, 1, 1, 1], dtype=np.uint8)
    scores = np.array([0.1, 0.2, 0.3, 0.25, 0.5, 0.9], dtype=np.float32)
    result = _select_threshold(labels, scores, "target_recall", 2 / 3)
    assert result["threshold"] == 0.5
    assert result["recall"] == 2 / 3
    assert result["precision"] == 1.0


def test_f1_threshold_is_selected_from_labeled_validation_data() -> None:
    labels = np.array([0, 0, 0, 1, 1, 1], dtype=np.uint8)
    scores = np.array([0.1, 0.2, 0.3, 0.25, 0.5, 0.9], dtype=np.float32)
    result = _select_threshold(labels, scores, "f1", 0.9)
    assert result["f1"] >= 0.8
    assert result["precision"] >= 2 / 3
