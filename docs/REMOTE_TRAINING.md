# Remote GPU training

AETHER provides an opt-in GitHub Actions workflow for a GPU runner that the repository owner has already configured. Standard GitHub-hosted runners are not assumed to provide a GPU.

## Runner requirements

Configure a trusted, isolated self-hosted GitHub Actions runner with labels:

- self-hosted
- linux
- x64
- gpu

Install a compatible Python, PyTorch CUDA build, and NVIDIA driver on that runner. Restrict the runner to this repository, do not use it for untrusted pull-request code, and remove it when no longer needed. The workflow runs only through manual dispatch.

## Dataset handling

Place an approved dataset and its JSON provenance manifest on the runner at the configured paths before starting a run. The manifest must pass aether-verify-dataset. The workflow uploads checkpoints and evaluation reports as GitHub Actions artifacts; it does not upload the source dataset.

## Start a run

Open Actions → AETHER Remote GPU Training → Run workflow. Supply the paths to the already-staged dataset and manifest, plus a bounded step count. The workflow is deliberately not triggered by pull requests or arbitrary pushes.

## Artifact storage

Artifacts are uploaded with a finite retention period. Download them from the completed workflow run's Artifacts section. GitHub Actions artifacts are convenient experiment outputs, not a permanent model registry or a substitute for backups. Do not put credentials, private datasets, or personal data in artifacts.

No cloud credentials are required by this repository workflow. Any external compute account, billing, or storage service must be configured separately by an authorized account owner.
