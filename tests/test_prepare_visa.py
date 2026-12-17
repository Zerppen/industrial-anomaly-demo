import csv
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.prepare_visa import binary_mask_array, prepare_dataset


def test_binary_mask_array_collapses_nonzero_defect_ids() -> None:
    source = Image.fromarray(np.array([[0, 1, 3], [0, 17, 255]], dtype=np.uint8))
    result = binary_mask_array(source)
    assert result.dtype == np.uint8
    assert result.tolist() == [[0, 255, 255], [0, 255, 255]]


def test_prepare_dataset_builds_official_one_class_layout(tmp_path: Path) -> None:
    source = tmp_path / "official"
    output = tmp_path / "prepared"
    normal_rel = "candle/Data/Images/Normal/0001.JPG"
    anomaly_rel = "candle/Data/Images/Anomaly/000.JPG"
    mask_rel = "candle/Data/Masks/Anomaly/000.png"
    normal_path = source / normal_rel
    anomaly_path = source / anomaly_rel
    mask_path = source / mask_rel
    for path in (normal_path, anomaly_path, mask_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (12, 12), (100, 100, 100)).save(normal_path)
    Image.new("RGB", (12, 12), (200, 30, 30)).save(anomaly_path)
    Image.fromarray(np.array([[0, 1], [7, 0]], dtype=np.uint8)).save(mask_path)

    split_file = tmp_path / "1cls.csv"
    with split_file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("object", "split", "label", "image", "mask"))
        writer.writerow(("candle", "train", "normal", normal_rel, ""))
        writer.writerow(("candle", "test", "anomaly", anomaly_rel, mask_rel))

    assert prepare_dataset(source, split_file, output, {"candle"}) == 2
    assert (output / "candle/train/good/0001.JPG").is_file()
    assert (output / "candle/test/bad/000.JPG").is_file()
    prepared_mask = np.asarray(Image.open(output / "candle/ground_truth/bad/000.png"))
    assert prepared_mask.tolist() == [[0, 255], [255, 0]]
