import torch
from anomalib.models import Patchcore as AnomalibPatchcore

from src.models.patchcore import PatchCore


def test_adapter_uses_anomalib_patchcore_model() -> None:
    model = PatchCore(device="cpu", pretrained=False, backbone="resnet18")
    assert isinstance(model.anomalib_model, AnomalibPatchcore)

    images = torch.randn(1, 3, 64, 64)
    embeddings = model.collect_embeddings(images)
    assert embeddings.ndim == 2
    assert embeddings.shape[0] > 0
    model.set_memory_bank(embeddings[:32])

    scores, anomaly_maps = model.predict(images)
    assert scores.shape == (1,)
    assert anomaly_maps.shape == (1, 1, 64, 64)
    assert torch.isfinite(scores).all()
    assert torch.isfinite(anomaly_maps).all()