"""Training entry point for small, experimental AETHER runs."""

import argparse
import json
import random
from pathlib import Path

import torch

from aether.config import ModelConfig
from aether.data import get_batch, load_token_data
from aether.model import AetherLanguageModel


def evaluate(
    model: AetherLanguageModel,
    data: torch.Tensor,
    *,
    batch_size: int,
    context_length: int,
    device: torch.device,
    batches: int = 10,
) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for _ in range(batches):
            x, y = get_batch(
                data,
                batch_size=batch_size,
                context_length=context_length,
                device=device,
            )
            _, loss = model(x, y)
            if loss is not None:
                losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def train(args: argparse.Namespace) -> Path:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    config = ModelConfig(
        context_length=args.context_length,
        embedding_dim=args.embedding_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        dropout=args.dropout,
    )
    train_data, validation_data = load_token_data(args.dataset)
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = AetherLanguageModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    for step in range(1, args.steps + 1):
        x, y = get_batch(
            train_data,
            batch_size=args.batch_size,
            context_length=config.context_length,
            device=device,
        )
        _, loss = model(x, y)
        if loss is None:
            raise RuntimeError("training loss was not produced")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if step == 1 or step % args.log_interval == 0 or step == args.steps:
            val_loss = evaluate(
                model,
                validation_data,
                batch_size=args.batch_size,
                context_length=config.context_length,
                device=device,
                batches=args.eval_batches,
            )
            print(
                json.dumps(
                    {
                        "step": step,
                        "train_loss": round(loss.item(), 5),
                        "validation_loss": round(val_loss, 5),
                        "device": str(device),
                    }
                ),
                flush=True,
            )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": config.to_dict(),
            "training": {
                "steps": args.steps,
                "seed": args.seed,
                "dataset": str(args.dataset),
            },
        },
        output,
    )
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="UTF-8 text training corpus")
    parser.add_argument("--output", default="artifacts/aether-checkpoint.pt")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--context-length", type=int, default=128)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--device", default=None, help="Optional torch device, e.g. cpu or cuda")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.steps < 1 or args.log_interval < 1 or args.eval_batches < 1:
        raise SystemExit("steps, log-interval, and eval-batches must be positive")
    print(f"Saved checkpoint: {train(args)}")


if __name__ == "__main__":
    main()
