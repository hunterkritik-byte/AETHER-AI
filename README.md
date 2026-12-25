# AETHER AI

**An independent language-model research project, built from random initialization.**

AETHER is an experimental decoder-only Transformer project. The repository contains the model implementation, a deterministic byte-level tokenizer, a reproducible training entry point, checkpoint output, and automated quality checks.

> **Research status:** early experimental baseline. This is not a production-ready assistant, a validated cybersecurity analyst, or a model trained on a large corpus. No pretrained model weights or hosted model API are used by the core model.

## Project principles

- **Train from scratch:** model parameters are randomly initialized.
- **Reproducibility:** explicit configuration, fixed seeds, train/validation split, and checkpoint metadata.
- **Small first, scale carefully:** validate the full pipeline with small experiments before seeking larger compute.
- **Defensive security scope:** future security-oriented features will focus on explanation, detection, secure development, and authorized defensive workflows.
- **Evidence over claims:** publish evaluation methods and limitations alongside results.

## Current components

| Component | Status | Purpose |
|---|---|---|
| aether.config | Implemented | Validated Transformer configuration |
| aether.tokenizer | Implemented | UTF-8 byte tokenizer with BOS/EOS IDs |
| aether.model | Implemented | Decoder-only causal Transformer |
| aether.data | Implemented | Text loading, train/validation split, next-token batches |
| aether.train | Implemented | Training CLI and checkpoint saving |
| aether.evaluate | Implemented | Held-out cross-entropy/perplexity reports with hashes and seed |
| aether.dataset_manifest | Implemented | License/provenance approval and SHA-256 integrity gate |
| Remote GPU workflow | Implemented | Manual dispatch on a trusted self-hosted GPU runner; artifacts retained 14 days |
| GitHub Actions | Implemented | Ruff linting and CPU test suite |

## Repository layout

```text
.
├── .github/workflows/
│   ├── ci.yml
│   ├── smoke-test.yml
│   └── remote-gpu-training.yml
├── data/smoke/
│   ├── manifest.json
│   └── smoke_corpus.txt
├── docs/
│   ├── DATASETS_AND_EVALUATION.md
│   └── REMOTE_TRAINING.md
├── src/aether/
│   ├── config.py
│   ├── data.py
│   ├── model.py
│   ├── tokenizer.py
│   ├── train.py
│   ├── evaluate.py
│   ├── dataset_manifest.py
│   ├── checkpoint.py
│   └── infer.py
├── tests/
├── pyproject.toml
└── README.md
```

## Web playground

A static browser interface is in [`web/`](web/). It can be deployed as a static site. To generate text, connect an AETHER inference API that accepts `POST {prompt, max_new_tokens}` and returns `{text}`. The current PyTorch checkpoint is not browser-native, so this UI does not claim to run the model without that backend.

## Development

Python 3.10+ is required. Install the project and development tools:

```bash
python -m pip install -e ".[dev]"
ruff check .
pytest -q
```

PyTorch installation may need a platform-specific build for your CPU or accelerator. See the official PyTorch installation selector for the appropriate command.

## Run the final test version (no local computer needed)

A tiny, original synthetic corpus and provenance manifest are included for an end-to-end smoke test. On GitHub, open **Actions → AETHER End-to-End Smoke Test → Run workflow**. It installs AETHER on a temporary CPU runner, verifies the dataset hash and manifest, trains a tiny model for 20 steps, evaluates it, and uploads the checkpoint plus JSON report as a downloadable workflow artifact. This is a pipeline test, not meaningful model training or a cybersecurity benchmark. Results appear under the completed run's **Artifacts** section. See [the smoke-test workflow](.github/workflows/smoke-test.yml).

## Train the defensive starter model

An original synthetic instruction corpus is available at `data/seed/defensive_instructions.txt`, with a SHA-256 and license/provenance manifest. It contains defensive software-engineering guidance only. Verify it before training:

```bash
aether-verify-dataset --manifest data/seed/manifest.json
```

For a reproducible CPU starter run without using your laptop, open **Actions → AETHER Defensive Model Training → Run workflow**. The workflow trains the model from random initialization and uploads a checkpoint, held-out text-prediction report, and experiment metadata. It is a small baseline experiment, not a capable cybersecurity assistant. Do not use its output for real security decisions.

The trainer now supports gradient accumulation, AdamW weight decay, linear learning-rate warmup, cosine decay, and effective-batch-size metadata. These improve experiment control but cannot compensate for limited data or compute.

## Run a small experiment

Prepare a UTF-8 plain-text corpus that you have permission to use. Keep private, confidential, or personal data out of training datasets.

```bash
aether-train \\
  --dataset ./data/research_corpus.txt \\
  --steps 1000 \\
  --context-length 128 \\
  --batch-size 16 \\
  --output ./artifacts/aether-checkpoint.pt
```

The trainer automatically selects CUDA when available, otherwise CPU. The checkpoint contains model weights, configuration, and run metadata. Generate a held-out report with `aether-evaluate --checkpoint ./artifacts/aether-checkpoint.pt --dataset ./data/research_corpus.txt`. Verify a provenance manifest before using a dataset with `aether-verify-dataset --manifest ./data/manifests/corpus.json`. The manual remote GPU workflow requires a trusted self-hosted GPU runner; see [remote training documentation](docs/REMOTE_TRAINING.md).

## Training data and licensing

Dataset selection is a separate research responsibility. Record each dataset's source, license, permitted use, collection date, and preprocessing steps before using it. Do not commit private datasets, credentials, generated checkpoints, or large model artifacts to Git.

## Model architecture

See [model architecture and training](docs/MODEL_ARCHITECTURE.md) for the current Transformer design, training controls, dataset policy, known limitations, and next milestones.

## Research and evaluation

- [x] Add next-token evaluation reports (cross-entropy, perplexity, hashes, seed)
- [x] Add dataset provenance manifests and SHA-256 verification
- [x] Add manual remote GPU training workflow and expiring artifact storage
- [x] Research defensive datasets and task-specific evaluation metrics

See [dataset and evaluation research](docs/DATASETS_AND_EVALUATION.md) and [remote GPU training](docs/REMOTE_TRAINING.md). The current evaluator measures language-model text prediction only; it does not establish cybersecurity competence.

## Safety and responsible use

AETHER's planned security capabilities are intended for defensive research and systems the operator is authorized to assess. The project will prioritize safe-by-default behavior, clear authorization boundaries, privacy, and human review.

## License

Apache License 2.0. See [LICENSE](LICENSE).
