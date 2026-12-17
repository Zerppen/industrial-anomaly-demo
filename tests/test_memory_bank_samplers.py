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

def test_kcenter_bank_caps_at_quarter_candidate_pool() -> None:
    bank = kcenter_greedy.build_kcenter_bank(
        iter(_stream()), capacity=1000, candidate_size=8, seed=42
    )
    assert bank.shape[0] <= 2  # min(capacity, candidate // 4)
    assert torch.isfinite(bank).all()