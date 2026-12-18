import numpy as np
import torch

from src.experiments import evaluator

class _StubModel:
    def __init__(self):
        self.image_scores = torch.tensor([0.1, 0.2, 0.8, 0.9])
        self.maps = torch.zeros(4, 1, 8, 8)
        # make the last two (anomalous) maps hot
        self.maps[2:, :, 4:, 4:] = 1.0

    def predict(self, images):
        return self.image_scores.clone(), self.maps.clone()

def _loader():
    images = torch.randn(4, 3, 8, 8)
    labels = torch.tensor([0, 0, 1, 1])
    masks = torch.zeros(4, 1, 8, 8)
    masks[2:, :, 4:, 4:] = 1.0
    paths = ["a.png", "b.png", "c.png", "d.png"]
    return [(images, labels, masks, paths)]

def test_evaluate_split_image_and_pixel_metrics() -> None:
    result = evaluator.evaluate_split(_StubModel(), _loader(),
                                      image_threshold=0.5, pixel_threshold=0.5,
                                      pixel_metric_size=8)
    assert result["test_images"] == 4
    assert result["anomalous_images"] == 2
    assert result["image"]["recall"] == 1.0
    assert result["image"]["false_positive_rate"] == 0.0
    assert result["image"]["roc_auc"] == 1.0
    assert result["pixel"]["recall"] == 1.0
    assert len(result["samples"]) == 4

def test_save_confusion_matrix_writes_png(tmp_path) -> None:
    dest = tmp_path / "cm.png"
    evaluator.save_confusion_matrix([[2, 0], [0, 2]], "title", dest)
    assert dest.is_file() and dest.stat().st_size > 0