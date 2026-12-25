import torch

from aether.checkpoint import load_checkpoint
from aether.config import ModelConfig
from aether.model import AetherLanguageModel


def test_checkpoint_round_trip(tmp_path) -> None:
    config = ModelConfig(
        context_length=8,
        embedding_dim=16,
        num_heads=4,
        num_layers=1,
        dropout=0.0,
    )
    model = AetherLanguageModel(config)
    path = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": config.to_dict(),
            "training": {"steps": 12, "seed": 42},
        },
        path,
    )

    restored, metadata = load_checkpoint(path)
    assert restored.config == config
    assert metadata == {"steps": 12, "seed": 42}
    assert not restored.training
