# AETHER model architecture and training

## Current model

AETHER is an original decoder-only Transformer initialized from random weights. It does not load a pretrained checkpoint or call a hosted language-model API.

The current baseline contains:

- UTF-8 byte-level tokenization (256 byte values plus BOS and EOS special IDs).
- Learned token and position embeddings.
- Causal multi-head self-attention using PyTorch scaled dot-product attention.
- Pre-normalized Transformer blocks with GELU feed-forward layers and residual connections.
- Tied input-token and output-language-model weights.
- Autoregressive next-token generation.

The default configuration is 4 layers, 4 attention heads, 128 embedding dimensions, and a 128-token context. Training experiments can override these values. The small CPU starter workflow deliberately uses a smaller 2-layer, 64-dimensional configuration.

## Training pipeline

The training CLI supports:

- Reproducible random seeds.
- A held-out sequential validation split.
- AdamW optimization and gradient clipping.
- Gradient accumulation to increase effective batch size when memory is limited.
- Linear learning-rate warmup followed by cosine decay.
- Configurable weight decay.
- Validation loss logging.
- Checkpoints containing weights, model configuration, and experiment metadata.

The defensive starter workflow verifies the dataset manifest, trains from random initialization on CPU, evaluates held-out next-token prediction, and uploads the checkpoint and reports as a finite-retention workflow artifact.

## Dataset policy

The initial defensive instruction corpus is original synthetic text written for this repository. Its manifest records its source, license, intended use, date, path, and SHA-256. It is a development seed, not a representative corpus and not a benchmark.

Before adding external material, verify the exact source terms and training permissions. Keep personal, confidential, and private data out of training. Keep benchmark test splits separate from training.

## Known limitations

- Byte-level tokens are inefficient for natural language and source code compared with a well-trained subword tokenizer.
- The starter corpus is far too small to produce a generally capable assistant.
- Next-token loss and perplexity measure text prediction only. They do not demonstrate secure code review, vulnerability detection, factual accuracy, or safe behavior.
- A small randomly initialized model can produce incoherent or fabricated output. Never rely on it for security decisions.
- A production-quality model requires a much larger licensed corpus, a subword tokenizer trained on that corpus, sustained compute, task-specific evaluations, safety testing, and independent review.

## Next model milestones

1. Implement and test a versioned subword tokenizer with byte fallback and checkpoint compatibility.
2. Expand the approved corpus with high-quality defensive software-engineering and security-advisory examples.
3. Add held-out task benchmarks for bounded CWE classification, advisory-field extraction, and secure-code explanation.
4. Compare model sizes and training configurations using reproducible experiment reports.
5. Add checkpoint versioning and a controlled release process only after evaluation gates pass.
