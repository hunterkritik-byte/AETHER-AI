"""Checkpoint serialization helpers."""

from pathlib import Path
from typing import Any

import torch

from aether.config import ModelConfig
from aether.model import AetherLanguageModel


def load_checkpoint(
    path: str | Path, *, device: torch.device | str = "cpu"
) -> tuple[AetherLanguageModel, dict[str, Any]]:
    """Load an AETHER checkpoint containing weights and plain metadata."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint must contain a dictionary")
    if "model_config" not in checkpoint or "model_state_dict" not in checkpoint:
        raise ValueError("checkpoint is missing model_config or model_state_dict")

    config = ModelConfig(**checkpoint["model_config"])
    model = AetherLanguageModel(config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model, checkpoint.get("training", {})
