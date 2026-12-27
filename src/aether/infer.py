"""Generate text from a locally available AETHER checkpoint."""

import argparse

import torch

from aether.checkpoint import load_checkpoint
from aether.tokenizer import ByteTokenizer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--device", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.max_new_tokens < 0:
        raise SystemExit("max-new-tokens cannot be negative")
    if args.temperature <= 0:
        raise SystemExit("temperature must be positive")

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model, _ = load_checkpoint(args.checkpoint, device=device)
    tokenizer = ByteTokenizer()
    prompt_ids = tokenizer.encode(args.prompt)
    if not prompt_ids:
        raise SystemExit("prompt must contain at least one character")

    tokens = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated = model.generate(
        tokens, args.max_new_tokens, temperature=args.temperature,
        repetition_penalty=1.0,
    )
    print(tokenizer.decode(generated[0].tolist()))


if __name__ == "__main__":
    main()
