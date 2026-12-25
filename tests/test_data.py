from pathlib import Path

import pytest
import torch

from aether.data import get_batch, load_token_data


def test_load_token_data_splits_text(tmp_path: Path) -> None:
    dataset = tmp_path / "corpus.txt"
    dataset.write_text("abcdefghijklmnopqrstuvwxyz", encoding="utf-8")
    train, validation = load_token_data(dataset, validation_fraction=0.2)
    assert train.numel() + validation.numel() == 26
    assert train.numel() == 20
    assert validation.numel() == 6


def test_load_token_data_rejects_tiny_dataset(tmp_path: Path) -> None:
    dataset = tmp_path / "tiny.txt"
    dataset.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="too small"):
        load_token_data(dataset)


def test_get_batch_has_next_token_alignment() -> None:
    data = torch.arange(30)
    x, y = get_batch(
        data,
        batch_size=4,
        context_length=5,
        device=torch.device("cpu"),
    )
    assert x.shape == y.shape == (4, 5)
    assert torch.equal(y[:, :-1], x[:, 1:])
