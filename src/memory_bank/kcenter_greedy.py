"""Bounded KCenterGreedy memory bank from a cached feature stream."""

from __future__ import annotations

from typing import Iterator

import numpy as np
import torch
from anomalib.models.components import KCenterGreedy

def build_kcenter_bank(
    arrays: Iterator[np.ndarray],
    capacity: int,
    candidate_size: int,
    seed: int,
) -> torch.Tensor:
    """Reservoir a bounded candidate pool, then KCenterGreedy down to the bank.

    Mirrors ``src.engine.trainer._fit_memory_bank``'s kcenter branch so cached
    and live extraction produce equivalent banks for the same seed. The final
    bank is at most ``min(capacity, candidate_size // 4)`` rows.
    """
    if capacity < 1:
        raise ValueError("capacity must be positive")
    if candidate_size < 2:
        raise ValueError("candidate_size must be at least 2")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    selected: torch.Tensor | None = None
    selected_keys: torch.Tensor | None = None
    for array in arrays:
        features = torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))
        if features.ndim != 2 or features.shape[0] == 0:
            continue
        keys = torch.rand(features.shape[0], generator=generator)
        if selected is None:
            candidates = features
            candidate_keys = keys
        else:
            candidates = torch.cat((selected, features), dim=0)
            candidate_keys = torch.cat((selected_keys, keys), dim=0)
        if candidates.shape[0] > candidate_size:
            selected_keys, indices = torch.topk(candidate_keys, k=candidate_size, sorted=False)
            selected = candidates.index_select(0, indices)
        else:
            selected = candidates
            selected_keys = candidate_keys
    if selected is None or selected.shape[0] == 0:
        raise RuntimeError("No patch features were provided for the kcenter bank")
    target = min(capacity, max(1, candidate_size // 4))
    if selected.shape[0] > target:
        ratio = target / selected.shape[0]
        selected = KCenterGreedy(embedding=selected, sampling_ratio=ratio).sample_coreset()
    return selected.detach().to(dtype=torch.float32).contiguous()