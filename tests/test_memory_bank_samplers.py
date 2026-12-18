from __future__ import annotations

import numpy as np
import torch

from src.memory_bank import kcenter_greedy, random_sampler

def _stream():
    return [np.arange(20, dtype=np.float32).reshape(10, 2), np.arange(20, 40, dtype=np.float32).reshape(10, 2)]

def test_random_bank_caps_at_capacity() -> None:
    bank = random_sampler.build_random_bank(iter(_stream()), capacity=7, seed=42)
    assert bank.shape[0] <= 7
    assert bank.shape[1] == 2
    assert torch.isfinite(bank).all()

def test_random_bank_returns_all_when_stream_smaller_than_capacity() -> None:
    bank = random_sampler.build_random_bank(iter(_stream()), capacity=100, seed=42)
    assert bank.shape[0] == 20

def test_effective_candidate_size_grows_to_four_x_capacity() -> None:
    assert kcenter_greedy.effective_candidate_size(50_000, 100_000) == 200_000
    assert kcenter_greedy.effective_candidate_size(10_000, 100_000) == 100_000

def test_kcenter_bank_honors_capacity_when_pool_was_undersized() -> None:
    # Previously candidate=100 silently capped a capacity=80 request at 25.
    # Auto-grow makes capacity reachable when the stream is large enough.
    rng = np.random.default_rng(0)
    parts = [rng.standard_normal((100, 4), dtype=np.float32) for _ in range(8)]
    bank = kcenter_greedy.build_kcenter_bank(
        iter(parts), capacity=80, candidate_size=100, seed=42
    )
    assert bank.shape[0] == 80
    assert bank.shape[1] == 4
    assert torch.isfinite(bank).all()

def test_kcenter_bank_caps_at_stream_size() -> None:
    bank = kcenter_greedy.build_kcenter_bank(
        iter(_stream()), capacity=1000, candidate_size=8, seed=42
    )
    assert bank.shape[0] == 20  # only 20 rows in the stream
    assert torch.isfinite(bank).all()
