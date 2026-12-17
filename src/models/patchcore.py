"""Memory-bank PatchCore with bounded CPU nearest-neighbor search for MPS systems."""

from __future__ import annotations

from importlib.metadata import version
from typing import Any

import torch
from anomalib.models import Patchcore as AnomalibPatchcore
from torch import nn


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve an explicit device, preferring Apple MPS when available."""
    requested = requested.lower()
    if requested == "auto":
        if torch.backends.mps.is_available() and torch.backends.mps.is_built():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if requested == "mps":
        if not (torch.backends.mps.is_available() and torch.backends.mps.is_built()):
            raise RuntimeError("MPS was requested but is not available in this PyTorch build.")
        return torch.device("mps")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if requested not in {"cpu", "cuda"}:
        raise ValueError(f"Unsupported device {requested!r}; use auto, mps, cpu, or cuda.")
    return torch.device(requested)


class PatchCore(nn.Module):
    """Adapter around Anomalib's Patchcore with bounded memory-bank fitting."""

    def __init__(
        self,
        device: str | torch.device = "cpu",
        pretrained: bool = True,
        backbone: str = "resnet18",
        layers: tuple[str, ...] = ("layer2", "layer3"),
        num_neighbors: int = 1,
        coreset_sampling_ratio: float = 0.1,
    ) -> None:
        super().__init__()
        self.device = torch.device(device)
        if not 0.0 < coreset_sampling_ratio <= 1.0:
            raise ValueError("coreset_sampling_ratio must be in (0, 1]")
        self.anomalib_model = AnomalibPatchcore(
            backbone=backbone,
            layers=layers,
            pre_trained=pretrained,
            coreset_sampling_ratio=coreset_sampling_ratio,
            num_neighbors=num_neighbors,
            precision="float32",
            pre_processor=False,
            post_processor=False,
            evaluator=False,
            visualizer=False,
        ).to(self.device)

    @property
    def core(self) -> nn.Module:
        """Return Anomalib's concrete PatchcoreModel implementation."""
        return self.anomalib_model.model

    @property
    def memory_bank(self) -> torch.Tensor:
        return self.core.memory_bank

    @torch.no_grad()
    def collect_embeddings(self, images: torch.Tensor) -> torch.Tensor:
        """Extract patch vectors with Anomalib's PatchcoreModel training path."""
        self.core.train()
        embeddings = self.core(images.to(self.device, dtype=torch.float32))
        # The Lightning fit lifecycle normally retains all batches here. Consume
        # each output immediately to keep the streaming coreset memory-bounded.
        self.core.embedding_store.clear()
        return embeddings.detach().to(device="cpu", dtype=torch.float32)

    def set_memory_bank(self, memory_bank: torch.Tensor) -> None:
        """Install the bounded coreset in Anomalib's registered memory-bank buffer."""
        bank = memory_bank.detach().to(device=self.device, dtype=torch.float32).contiguous()
        if bank.ndim != 2 or bank.shape[0] == 0:
            raise ValueError("memory_bank must be a non-empty [N, C] tensor")
        if not torch.isfinite(bank).all():
            raise ValueError("memory_bank contains non-finite values")
        self.core.memory_bank = bank

    @torch.inference_mode()
    def predict(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return Anomalib image scores [B] and maps [B, 1, H, W]."""
        self.core.eval()
        prediction = self.core(images.to(self.device, dtype=torch.float32))
        return prediction.pred_score.detach().cpu(), prediction.anomaly_map.detach().cpu()

    def checkpoint_state(self, metadata: dict[str, Any]) -> dict[str, Any]:
        if self.memory_bank.shape[0] == 0:
            raise RuntimeError("Cannot checkpoint a model without a fitted memory bank")
        return {
            "format_version": 2,
            "anomalib_version": version("anomalib"),
            "memory_bank": self.memory_bank.detach().cpu(),
            "metadata": metadata,
        }
