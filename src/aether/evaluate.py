"""Evaluate a checkpoint on a held-out text split and write a JSON report."""

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import torch

from aether.checkpoint import load_checkpoint
from aether.data import get_batch, load_token_data


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@torch.no_grad()
def evaluate_checkpoint(
    checkpoint_path: str | Path,
    dataset_path: str | Path,
    *,
    batches: int = 20,
    batch_size: int = 16,
    device: str | None = None,
    seed: int = 42,
) -> dict[str, object]:
    """Compute held-out next-token loss and perplexity."""
    if batches < 1 or batch_size < 1:
        raise ValueError("batches and batch_size must be positive")

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    selected_device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model, training_metadata = load_checkpoint(checkpoint_path, device=selected_device)
    _, validation_data = load_token_data(dataset_path)
    context_length = model.config.context_length
    if validation_data.numel() <= context_length:
        raise ValueError("validation split must contain more tokens than context_length")

    model.eval()
    losses = []
    tokens = 0
    for _ in range(batches):
        x, y = get_batch(
            validation_data,
            batch_size=batch_size,
            context_length=context_length,
            device=selected_device,
        )
        _, loss = model(x, y)
        if loss is None:
            raise RuntimeError("model did not return an evaluation loss")
        losses.append(float(loss.item()))
        tokens += int(y.numel())

    mean_loss = sum(losses) / len(losses)
    return {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint": {
            "path": str(checkpoint_path),
            "sha256": sha256_file(checkpoint_path),
        },
        "dataset": {
            "path": str(dataset_path),
            "sha256": sha256_file(dataset_path),
            "validation_tokens_sampled": tokens,
        },
        "model_config": model.config.to_dict(),
        "training_metadata": training_metadata,
        "evaluation": {
            "task": "next_token_prediction",
            "batches": batches,
            "seed": seed,
            "batch_size": batch_size,
            "mean_cross_entropy": mean_loss,
            "perplexity": math.exp(min(mean_loss, 80.0)),
            "device": str(selected_device),
        },
        "limitations": [
            "Perplexity measures text prediction, not cybersecurity competence.",
            "The validation split is derived from the supplied text file.",
            "This report does not establish generalization to external datasets.",
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", default="artifacts/evaluation.json")
    parser.add_argument("--batches", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = evaluate_checkpoint(
        args.checkpoint,
        args.dataset,
        batches=args.batches,
        batch_size=args.batch_size,
        device=args.device,
        seed=args.seed,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["evaluation"], indent=2))
    print(f"Evaluation report: {output}")


if __name__ == "__main__":
    main()
