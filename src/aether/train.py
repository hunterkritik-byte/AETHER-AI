"""Training entry point for small, experimental AETHER runs."""

import argparse
import json
import math
import random
from pathlib import Path

import torch

from aether.config import ModelConfig
from aether.data import get_batch, load_token_data
from aether.model import AetherLanguageModel


def learning_rate_at_step(
    step: int,
    *,
    total_steps: int,
    base_learning_rate: float,
    warmup_steps: int,
    min_lr_ratio: float,
) -> float:
    """Linear warmup followed by cosine decay to a configurable LR floor."""
    if total_steps < 1 or step < 1:
        raise ValueError("step and total_steps must be positive")
    if base_learning_rate <= 0:
        raise ValueError("base_learning_rate must be positive")
    if not 0.0 <= min_lr_ratio <= 1.0:
        raise ValueError("min_lr_ratio must be between 0 and 1")
    warmup = min(max(warmup_steps, 0), total_steps - 1)
    if warmup and step <= warmup:
        return base_learning_rate * step / warmup
    decay_steps = max(total_steps - warmup, 1)
    progress = min(max((step - warmup) / decay_steps, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_learning_rate * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def evaluate(
    model: AetherLanguageModel,
    data: torch.Tensor,
    *,
    batch_size: int,
    context_length: int,
    device: torch.device,
    batches: int = 10,
) -> float:
    was_training = model.training
    model.eval()
    losses = []
    try:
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
    finally:
        model.train(was_training)
    if not losses:
        raise RuntimeError("evaluation did not produce any losses")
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
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    optimizer.zero_grad(set_to_none=True)

    for step in range(1, args.steps + 1):
        current_lr = learning_rate_at_step(
            step,
            total_steps=args.steps,
            base_learning_rate=args.learning_rate,
            warmup_steps=args.warmup_steps,
            min_lr_ratio=args.min_lr_ratio,
        )
        for group in optimizer.param_groups:
            group["lr"] = current_lr

        accumulated_loss = 0.0
        for _ in range(args.grad_accum_steps):
            x, y = get_batch(
                train_data,
                batch_size=args.batch_size,
                context_length=config.context_length,
                device=device,
            )
            _, loss = model(x, y)
            if loss is None:
                raise RuntimeError("training loss was not produced")
            (loss / args.grad_accum_steps).backward()
            accumulated_loss += loss.item() / args.grad_accum_steps

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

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
                        "train_loss": round(accumulated_loss, 5),
                        "validation_loss": round(val_loss, 5),
                        "learning_rate": current_lr,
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
                "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay,
                "warmup_steps": args.warmup_steps,
                "min_lr_ratio": args.min_lr_ratio,
                "grad_accum_steps": args.grad_accum_steps,
                "batch_size": args.batch_size,
                "effective_batch_size": args.batch_size * args.grad_accum_steps,
                "final_learning_rate": current_lr,
                "device": str(device),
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
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--context-length", type=int, default=128)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--device", default=None, help="Optional torch device, e.g. cpu or cuda")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if (
        args.steps < 1
        or args.log_interval < 1
        or args.eval_batches < 1
        or args.batch_size < 1
        or args.grad_accum_steps < 1
        or args.warmup_steps < 0
        or args.weight_decay < 0
        or not 0.0 <= args.min_lr_ratio <= 1.0
    ):
        raise SystemExit("training steps, batch sizes, warmup, and optimizer settings are invalid")
    print(f"Saved checkpoint: {train(args)}")


if __name__ == "__main__":
    main()
