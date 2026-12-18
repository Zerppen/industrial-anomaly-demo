"""Bounded KCenterGreedy memory bank from a cached feature stream."""

from __future__ import annotations

from typing import Iterator

import numpy as np
import torch
from anomalib.models.components import KCenterGreedy

def effective_candidate_size(capacity: int, candidate_size: int) -> int:
    """Ensure the candidate pool can support a bank of ``capacity`` rows.

    KCenter keeps at most ~1/4 of the candidate pool (same heuristic as the
    live trainer). When the configured candidate pool is too small for the
    requested absolute bank size, grow it so ``memory_bank_size`` trials are
    not silently capped (e.g. capacity=50_000 with candidate=100_000 used to
    produce a 25_000-row bank identical to the 25_000 trial).
    """
    if capacity < 1:
        raise ValueError("capacity must be positive")
    if candidate_size < 2:
        raise ValueError("candidate_size must be at least 2")
    return max(int(candidate_size), int(capacity) * 4)


def build_kcenter_bank(
    arrays: Iterator[np.ndarray],
    capacity: int,
    candidate_size: int,
    seed: int,
) -> torch.Tensor:
    """Reservoir a bounded candidate pool, then KCenterGreedy down to the bank.

    Mirrors ``src.engine.trainer._fit_memory_bank``'s kcenter branch so cached
    and live extraction produce equivalent banks for the same seed. The final
    bank is at most ``capacity`` rows; the candidate pool is auto-grown to
    ``max(candidate_size, 4 * capacity)`` so absolute bank sizes stay reachable.
    """
    pool_size = effective_candidate_size(capacity, candidate_size)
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
        if candidates.shape[0] > pool_size:
            selected_keys, indices = torch.topk(candidate_keys, k=pool_size, sorted=False)
            selected = candidates.index_select(0, indices)
        else:
            selected = candidates
            selected_keys = candidate_keys
    if selected is None or selected.shape[0] == 0:
        raise RuntimeError("No patch features were provided for the kcenter bank")
    # With pool_size >= 4 * capacity, candidate//4 never undercuts capacity.
    target = min(capacity, max(1, pool_size // 4), selected.shape[0])
    if selected.shape[0] > target:
        ratio = target / selected.shape[0]
        selected = KCenterGreedy(embedding=selected, sampling_ratio=ratio).sample_coreset()
    return selected.detach().to(dtype=torch.float32).contiguous()