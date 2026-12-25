import pytest

from aether.train import learning_rate_at_step


def test_learning_rate_warmup_increases_linearly() -> None:
    first = learning_rate_at_step(
        1, total_steps=100, base_learning_rate=1e-3, warmup_steps=10, min_lr_ratio=0.1
    )
    tenth = learning_rate_at_step(
        10, total_steps=100, base_learning_rate=1e-3, warmup_steps=10, min_lr_ratio=0.1
    )
    assert first == pytest.approx(1e-4)
    assert tenth == pytest.approx(1e-3)


def test_learning_rate_cosine_decay_reaches_floor() -> None:
    final = learning_rate_at_step(
        100, total_steps=100, base_learning_rate=1e-3, warmup_steps=10, min_lr_ratio=0.1
    )
    assert final == pytest.approx(1e-4)


def test_learning_rate_rejects_invalid_arguments() -> None:
    with pytest.raises(ValueError):
        learning_rate_at_step(
            0, total_steps=10, base_learning_rate=1e-3, warmup_steps=2, min_lr_ratio=0.1
        )
    with pytest.raises(ValueError):
        learning_rate_at_step(
            1, total_steps=10, base_learning_rate=1e-3, warmup_steps=2, min_lr_ratio=1.5
        )
