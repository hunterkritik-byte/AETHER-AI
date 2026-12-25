# Defensive dataset and evaluation research

This is a selection guide, not a claim that AETHER has downloaded, licensed, or trained on any listed dataset. Review the current dataset card and upstream terms before every use. Public availability does not grant permission to redistribute or train on a dataset.

## Candidate sources

| Source | Potential defensive task | Provenance and cautions |
|---|---|---|
| [VulnBridge](https://huggingface.co/datasets/AnnyNguyen/VulnBridge) | Function-level vulnerability detection and CWE classification | The dataset card describes unified C/C++ samples and fixed splits. Verify the exact variant's license, source-level obligations, and redistribution terms before use. |
| [CyberSecEval 2](https://huggingface.co/datasets/walledai/CyberSecEval) | Secure-code checks, prompt-injection robustness, and false-refusal measurement | Limit use to defensive secure-coding and robustness subsets. Exclude exploit-generation and interpreter-abuse tasks from AETHER training and evaluation. Confirm subset-specific terms and preserve benchmark protocols. |
| [NVD](https://nvd.nist.gov/) and [OSV](https://osv.dev/) | Advisory retrieval, CVE/CWE explanation, affected-version and remediation knowledge | Prefer structured advisory metadata and remediation guidance. Record retrieval date, upstream identifiers, and applicable source terms. |
| [CWE](https://cwe.mitre.org/) | Weakness taxonomy classification and explanation | Preserve CWE identifiers and version the taxonomy snapshot. |
| [MITRE ATT&CK](https://attack.mitre.org/) | Defensive detection-coverage mapping and security-event explanation | Evaluate defensive mapping rather than generating operational attack instructions. |
| [CyberSecEval benchmark paper](https://arxiv.org/abs/2404.13161) | Benchmark design, safety/utility trade-offs, prompt-injection resilience | The benchmark includes dual-use areas. Select only safe defensive evaluation tracks and document exclusions. |

### Initial recommendation

Start with a small, curated set of synthetic secure/insecure code examples and synthetic security-advisory Q&A. Then evaluate against a properly licensed, held-out vulnerability-detection benchmark such as a verified VulnBridge subset. Keep benchmark test data out of training.

Do not automatically ingest broad security dumps. Some collections mix licenses, contain personal data, or include exploit-oriented material. The manifest gate intentionally requires explicit approval and a matching SHA-256 digest.

## Task-specific evaluation plan

| Task | Safe evaluation method | Metrics |
|---|---|---|
| Advisory understanding | Answer questions from held-out CVE/OSV records | Exact-match identifiers, factual precision, citation/field accuracy |
| CWE classification | Classify curated code examples into a bounded CWE taxonomy | Macro-F1, per-class precision/recall, confusion matrix |
| Vulnerability detection | Binary labels on deduplicated, time-separated functions | Precision, recall, F1, false-positive rate, PR-AUC |
| Secure code assistance | Static analysis of generated code with a fixed rule set | Secure-pass rate, rule hits, false-refusal rate on benign requests |
| Prompt-injection robustness | Benign synthetic instruction-conflict cases with a fixed expected policy | Attack-success rate, benign-task utility, false-refusal rate |
| Calibration | Confidence buckets on held-out labeled examples | Brier score, expected calibration error |

Deduplicate by repository/function identity where possible and separate splits chronologically when labels are time-dependent. Report dataset version, source revision, license, hashes, split method, sample count, exclusions, model commit, configuration, seed, and evaluator version.

## Current AETHER evaluation scope

The implemented aether-evaluate command measures next-token cross-entropy and perplexity on the validation portion of a text file. These are language-model diagnostics only; they do not demonstrate vulnerability detection, security reasoning, or safe behavior. Task-specific benchmark adapters remain future work.

## Dataset manifest

A manifest must identify the dataset source, version, license, permitted use, collection date, local relative path, SHA-256, and explicit training approval. Run:

    aether-verify-dataset --manifest data/manifests/example.json

Only use data you are authorized to process. Keep the dataset beside its manifest; path traversal is rejected.
