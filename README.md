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
| GitHub Actions | Implemented | Ruff linting and CPU test suite |

## Repository layout

\`\`\`text
.
├── .github/workflows/ci.yml
├── src/aether/
│   ├── config.py
│   ├── data.py
│   ├── model.py
│   ├── tokenizer.py
│   └── train.py
├── tests/
├── pyproject.toml
└── README.md
\`\`\`

## Development

Python 3.10+ is required. Install the project and development tools:

\`\`\`bash
python -m pip install -e ".[dev]"
ruff check .
pytest -q
\`\`\`

PyTorch installation may need a platform-specific build for your CPU or accelerator. See the official PyTorch installation selector for the appropriate command.

## Run a small experiment

Prepare a UTF-8 plain-text corpus that you have permission to use. Keep private, confidential, or personal data out of training datasets.

\`\`\`bash
aether-train \\
  --dataset ./data/research_corpus.txt \\
  --steps 1000 \\
  --context-length 128 \\
  --batch-size 16 \\
  --output ./artifacts/aether-checkpoint.pt
\`\`\`

The trainer automatically selects CUDA when available, otherwise CPU. The checkpoint contains the model weights, model configuration, and basic run metadata. Large runs should use managed remote GPU compute; GitHub Actions is used here for source validation and small CPU tests, not large-scale model training.

## Training data and licensing

Dataset selection is a separate research responsibility. Record each dataset's source, license, permitted use, collection date, and preprocessing steps before using it. Do not commit private datasets, credentials, generated checkpoints, or large model artifacts to Git.

## Roadmap

- [x] Establish package structure and project configuration
- [x] Implement byte-level tokenizer
- [x] Implement randomly initialized causal Transformer
- [x] Add train/validation data handling
- [x] Add reproducible training CLI and checkpoint saving
- [x] Add unit tests and GitHub Actions CI
- [ ] Add checkpoint loading and inference CLI
- [ ] Add evaluation harness and experiment reports
- [ ] Add dataset manifests and provenance checks
- [ ] Add remote GPU training workflow and artifact storage
- [ ] Research defensive security datasets and task-specific evaluations

## Safety and responsible use

AETHER's planned security capabilities are intended for defensive research and systems the operator is authorized to assess. The project will prioritize safe-by-default behavior, clear authorization boundaries, privacy, and human review.

## License

Apache License 2.0. See [LICENSE](LICENSE).
