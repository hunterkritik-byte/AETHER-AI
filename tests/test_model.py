import pytest
import torch

from aether.config import ModelConfig
from aether.model import AetherLanguageModel


def tiny_config() -> ModelConfig:
    return ModelConfig(
        context_length=16,
        embedding_dim=32,
        num_heads=4,
        num_layers=2,
        dropout=0.0,
    )


def test_forward_returns_logits_and_loss() -> None:
    model = AetherLanguageModel(tiny_config())
    tokens = torch.randint(0, 258, (2, 8))
    logits, loss = model(tokens, tokens)
    assert logits.shape == (2, 8, 258)
    assert loss is not None
    assert torch.isfinite(loss)


def test_context_limit_is_enforced() -> None:
    model = AetherLanguageModel(tiny_config())
    with pytest.raises(ValueError, match="context_length"):
        model(torch.zeros((1, 17), dtype=torch.long))


def test_generate_appends_tokens() -> None:
    model = AetherLanguageModel(tiny_config())
    result = model.generate(torch.zeros((1, 4), dtype=torch.long), 3)
    assert result.shape == (1, 7)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"top_k": 0}, "top_k"),
        ({"repetition_penalty": 0.9}, "repetition_penalty"),
        ({"temperature": 0.0}, "temperature"),
    ],
)
def test_generate_rejects_invalid_sampling_settings(kwargs, message) -> None:
    model = AetherLanguageModel(tiny_config())
    with pytest.raises(ValueError, match=message):
        model.generate(torch.zeros((1, 4), dtype=torch.long), 1, **kwargs)
