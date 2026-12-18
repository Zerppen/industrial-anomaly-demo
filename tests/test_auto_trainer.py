"""Regression test: NoFeasibleModelError must not trigger a CPU re-run."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from src.experiments.model_selector import NoFeasibleModelError

ROOT = Path(__file__).resolve().parents[1]

def _load_auto_train():
    spec = importlib.util.spec_from_file_location(
        "auto_train_under_test", ROOT / "scripts" / "auto_train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def test_no_feasible_model_is_not_retried_on_cpu(monkeypatch) -> None:
    auto_train = _load_auto_train()
    calls: list = []

    def fake_run(config, category, device):
        calls.append(device)
        raise NoFeasibleModelError("no feasible model for this category")

    monkeypatch.setattr(auto_train, "run_category", fake_run)
    monkeypatch.setattr(auto_train.torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(auto_train.torch.backends.mps, "is_built", lambda: True)

    config = {"runtime": {"device": "mps", "mps_fallback_to_cpu": True}}
    with pytest.raises(NoFeasibleModelError):
        auto_train.run_category_with_fallback(config, "candle", device_override="mps")

    # Without the fix this would be ["mps", "cpu"] (a wasteful second full run).
    assert calls == ["mps"], f"expected a single run, got {calls}"

def test_genuine_runtime_error_still_falls_back_to_cpu(monkeypatch) -> None:
    auto_train = _load_auto_train()
    calls: list = []

    def fake_run(config, category, device):
        calls.append(device)
        if device != "cpu":
            raise RuntimeError("mps: operator missing")
        return {"ok": True}

    monkeypatch.setattr(auto_train, "run_category", fake_run)
    monkeypatch.setattr(auto_train.torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(auto_train.torch.backends.mps, "is_built", lambda: True)
    monkeypatch.setattr(auto_train.torch.mps, "empty_cache", lambda: None, raising=False)
    monkeypatch.setattr(auto_train.gc, "collect", lambda: 0)

    config = {"runtime": {"device": "mps", "mps_fallback_to_cpu": True}}
    result = auto_train.run_category_with_fallback(config, "candle", device_override="mps")
    assert result == {"ok": True}
    assert calls == ["mps", "cpu"]