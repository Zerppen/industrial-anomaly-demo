import torch

from src.engine.trainer import _fit_memory_bank


class _EmbeddingStub:
    def collect_embeddings(self, images: torch.Tensor) -> torch.Tensor:
        return images

    def set_memory_bank(self, bank: torch.Tensor) -> None:
        self.memory_bank = bank


def test_kcenter_sampler_caps_candidate_pool_and_bank() -> None:
    torch.manual_seed(4)
    images = torch.randn(16, 8)
    batch = (images, torch.zeros(16), torch.zeros(16, 1, 1, 1), [str(i) for i in range(16)])
    model = _EmbeddingStub()

    seen, bank_size = _fit_memory_bank(
        model, [batch], capacity=4, seed=7, strategy="kcenter", candidate_size=8
    )

    assert seen == 16
    assert bank_size == 2  # KCenter retains one quarter of its bounded candidate pool.
    assert model.memory_bank.shape == (2, 8)