"""A small deterministic byte-level tokenizer.

This tokenizer is intentionally simple: each UTF-8 byte maps to one token.
It is useful for a reproducible baseline, not a claim of optimal tokenization.
"""

from pathlib import Path

BOS_TOKEN_ID = 256
EOS_TOKEN_ID = 257
VOCAB_SIZE = 258


class ByteTokenizer:
    """Encode text as UTF-8 bytes with optional boundary tokens."""

    vocab_size = VOCAB_SIZE

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        token_ids = list(text.encode("utf-8"))
        if add_special_tokens:
            return [BOS_TOKEN_ID, *token_ids, EOS_TOKEN_ID]
        return token_ids

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = True) -> str:
        data = bytearray()
        for token_id in token_ids:
            if 0 <= token_id <= 255:
                data.append(token_id)
            elif token_id in (BOS_TOKEN_ID, EOS_TOKEN_ID) and skip_special_tokens:
                continue
            else:
                raise ValueError(f"Unknown token ID: {token_id}")
        return data.decode("utf-8", errors="replace")

    def encode_file(self, path: str | Path) -> list[int]:
        return self.encode(Path(path).read_text(encoding="utf-8"))
