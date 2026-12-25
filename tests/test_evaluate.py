import torch

from aether.config import ModelConfig
from aether.evaluate import evaluate_checkpoint
from aether.model import AetherLanguageModel


def test_evaluation_report_contains_metrics_and_hashes(tmp_path):
    config = ModelConfig(
        context_length=8,
        embedding_dim=16,
        num_heads=4,
        num_layers=1,
        dropout=0.0,
    )
    model = AetherLanguageModel(config)
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": config.to_dict(),
            "training": {"steps": 2, "seed": 42},
        },
        checkpoint,
    )
    dataset = tmp_path / "corpus.txt"
    dataset.write_text("AETHER synthetic evaluation corpus. " * 20, encoding="utf-8")

    report = evaluate_checkpoint(
        checkpoint, dataset, batches=2, batch_size=2, device="cpu"
    )

    assert report["evaluation"]["task"] == "next_token_prediction"
    assert report["evaluation"]["mean_cross_entropy"] > 0
    assert report["evaluation"]["perplexity"] > 1
    assert len(report["checkpoint"]["sha256"]) == 64
    assert len(report["dataset"]["sha256"]) == 64
