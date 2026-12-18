from __future__ import annotations

import numpy as np
import torch

from src.features import feature_cache

class _Loader(list):
    """A list of (images, labels, masks, paths) tuples acting as a DataLoader."""

class _StubModel:
    def collect_embeddings(self, images: torch.Tensor) -> torch.Tensor:
        # Each "image" row becomes one patch vector.
        return images.to(torch.float32)

def test_extract_then_stream_back_roundtrip(tmp_path) -> None:
    destination = tmp_path / "cache"
    loader = _Loader(
        [
            (torch.arange(6, dtype=torch.float32).reshape(3, 2), torch.zeros(3), torch.zeros(3, 1, 1, 1), ["a"]),
            (torch.arange(6, 10, dtype=torch.float32).reshape(2, 2), torch.zeros(2), torch.zeros(2, 1, 1, 1), ["b"]),
        ]
    )
    manifest = feature_cache.extract_features(_StubModel(), loader, destination, fingerprint="fp-v1")

    assert manifest["count"] == 5
    assert manifest["dim"] == 2
    assert feature_cache.is_valid(destination, expected_fingerprint="fp-v1")
    assert not feature_cache.is_valid(destination, expected_fingerprint="fp-v2")  # data changed

    arrays = list(feature_cache.iter_arrays(destination))
    stacked = np.concatenate(arrays, axis=0)
    assert stacked.shape == (5, 2)
    assert feature_cache.total_count(destination) == 5

def test_missing_cache_is_not_valid(tmp_path) -> None:
    assert not feature_cache.is_valid(tmp_path / "missing", expected_fingerprint="x")

def test_cache_key_is_stable_and_distinct() -> None:
    base = ("candle", "wide_resnet50_2", 256, ["layer2", "layer3"], "train")
    key_a = feature_cache.cache_key(feature_cache._params(*base))
    key_b = feature_cache.cache_key(feature_cache._params(*base))
    key_c = feature_cache.cache_key(feature_cache._params("candle", "resnet18", 256, ["layer2", "layer3"], "train"))
    assert key_a == key_b
    assert key_a != key_c


def test_cache_key_includes_pretrained_flag() -> None:
    # pretrained=False must not reuse ImageNet-pretrained embeddings.
    trained = feature_cache.cache_key(feature_cache._params(
        "candle", "wide_resnet50_2", 256, ["layer2", "layer3"], "train", pretrained=True))
    scratch = feature_cache.cache_key(feature_cache._params(
        "candle", "wide_resnet50_2", 256, ["layer2", "layer3"], "train", pretrained=False))
    assert trained != scratch