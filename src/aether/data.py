"""Dataset loading and next-token batch sampling."""

from pathlib import Path

import torch


def load_token_data(
    path: str | Path, *, validation_fraction: float = 0.1
) -> tuple[torch.Tensor, torch.Tensor]:
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    text = Path(path).read_text(encoding="utf-8")
    encoded = torch.tensor(list(text.encode("utf-8")), dtype=torch.long)
    split = int(len(encoded) * (1.0 - validation_fraction))
    if split < 2 or len(encoded) - split < 2:
        raise ValueError("dataset is too small for the requested train/validation split")
    return encoded[:split], encoded[split:]


def get_batch(
    data: torch.Tensor,
    *,
    batch_size: int,
    context_length: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if batch_size < 1 or context_length < 1:
        raise ValueError("batch_size and context_length must be positive")
    if data.numel() <= context_length:
        raise ValueError("dataset must contain more tokens than context_length")
    starts = torch.randint(data.numel() - context_length, (batch_size,))
    x = torch.stack([data[i : i + context_length] for i in starts])
    y = torch.stack([data[i + 1 : i + context_length + 1] for i in starts])
    return x.to(device), y.to(device)
