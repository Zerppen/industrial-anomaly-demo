"""Bounded random-reservoir memory bank from a cached feature stream."""

from __future__ import annotations

from typing import Iterator

import numpy as np
import torch

def build_random_bank(
    arrays: Iterator[np.ndarray],
    capacity: int,
    seed: int,
) -> torch.Tensor:
    """Reservoir-sample ``capacity`` patch vectors across a stream of [N, C] arrays.

    Sampling matches ``src.engine.trainer._fit_memory_bank``'s random branch: a
    bounded pool is kept by retaining the rows with the largest random keys.
    """
    if capacity < 1:
        raise ValueError("capacity must be positive")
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
        if candidates.shape[0] > capacity:
            selected_keys, indices = torch.topk(candidate_keys, k=capacity, sorted=False)
            selected = candidates.index_select(0, indices)
        else:
            selected = candidates
            selected_keys = candidate_keys
    if selected is None or selected.shape[0] == 0:
        raise RuntimeError("No patch features were provided for the random bank")
    return selected.detach().to(dtype=torch.float32).contiguous()


