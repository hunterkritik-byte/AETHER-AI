"""Decoder-only Transformer model initialized from random weights."""

import torch
from torch import nn
from torch.nn import functional as F

from aether.config import ModelConfig


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.embedding_dim // config.num_heads
        self.qkv = nn.Linear(config.embedding_dim, 3 * config.embedding_dim)
        self.proj = nn.Linear(config.embedding_dim, config.embedding_dim)
        self.dropout = config.dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, channels = x.shape
        qkv = self.qkv(x).view(
            batch_size, sequence_length, 3, self.num_heads, self.head_dim
        )
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        attended = attended.transpose(1, 2).contiguous().view(
            batch_size, sequence_length, channels
        )
        return self.proj(attended)


class FeedForward(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(config.embedding_dim, 4 * config.embedding_dim),
            nn.GELU(),
            nn.Linear(4 * config.embedding_dim, config.embedding_dim),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.embedding_dim)
        self.attention = CausalSelfAttention(config)
        self.norm2 = nn.LayerNorm(config.embedding_dim)
        self.feed_forward = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.norm1(x))
        return x + self.feed_forward(self.norm2(x))


class AetherLanguageModel(nn.Module):
    """A compact GPT-style model; no pretrained weights are loaded."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.embedding_dim)
        self.position_embedding = nn.Embedding(
            config.context_length, config.embedding_dim
        )
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.Sequential(
            *(TransformerBlock(config) for _ in range(config.num_layers))
        )
        self.final_norm = nn.LayerNorm(config.embedding_dim)
        self.language_head = nn.Linear(
            config.embedding_dim, config.vocab_size, bias=False
        )
        self.language_head.weight = self.token_embedding.weight

    def forward(
        self, token_ids: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape [batch, sequence]")
        _, sequence_length = token_ids.shape
        if sequence_length > self.config.context_length:
            raise ValueError("sequence exceeds configured context_length")

        positions = torch.arange(sequence_length, device=token_ids.device)
        x = self.token_embedding(token_ids) + self.position_embedding(positions)
        x = self.dropout(self.blocks(x))
        logits = self.language_head(self.final_norm(x))

        loss = None
        if targets is not None:
            if targets.shape != token_ids.shape:
                raise ValueError("targets must have the same shape as token_ids")
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1)
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        token_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        temperature: float = 0.8,
        top_k: int = 40,
        repetition_penalty: float = 1.08,
    ) -> torch.Tensor:
        """Generate with bounded sampling controls to reduce noisy continuations.

        These decoding controls can improve readability, but cannot compensate
        for an undertrained model or a small training corpus.
        """
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens cannot be negative")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        if repetition_penalty < 1.0:
            raise ValueError("repetition_penalty must be at least 1.0")
        was_training = self.training
        prompt_length = token_ids.size(1)
        self.eval()
        try:
            for _ in range(max_new_tokens):
                context = token_ids[:, -self.config.context_length :]
                logits, _ = self(context)
                next_token_logits = logits[:, -1, :].clone()

                if repetition_penalty > 1.0:
                    for batch_index in range(token_ids.size(0)):
                        # Penalize only tokens generated in this completion.
                        # Penalizing prompt bytes suppresses common letters and
                        # spaces in a byte-level model, severely damaging fluency.
                        generated_ids = token_ids[batch_index, prompt_length:]
                        if generated_ids.numel() == 0:
                            continue
                        seen = torch.unique(generated_ids)
                        seen_logits = next_token_logits[batch_index, seen]
                        next_token_logits[batch_index, seen] = torch.where(
                            seen_logits > 0,
                            seen_logits / repetition_penalty,
                            seen_logits * repetition_penalty,
                        )

                next_token_logits = next_token_logits / temperature
                k = min(top_k, next_token_logits.size(-1))
                threshold = torch.topk(next_token_logits, k, dim=-1).values[:, -1, None]
                next_token_logits = next_token_logits.masked_fill(
                    next_token_logits < threshold, float("-inf")
                )
                probabilities = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probabilities, num_samples=1)
                token_ids = torch.cat((token_ids, next_token), dim=1)
        finally:
            self.train(was_training)
        return token_ids
