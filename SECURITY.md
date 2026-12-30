# Security Policy

## Supported Versions

This repository is a research/engineering project. Security fixes are provided on a best-effort basis for the latest `master` branch.

| Version | Supported |
|---|---:|
| `master` (latest) | ✅ |
| Older commits / forks | ❌ |

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues.**

Preferred reporting method:
1. Open a **private GitHub Security Advisory** for this repository (Security tab → “Report a vulnerability”), if enabled.
2. If private advisories are not available, contact the maintainer privately via their GitHub profile: https://github.com/AungPyaeSoneUCS.

When reporting, include:
- A clear description of the issue and impact
- Steps to reproduce (PoC if possible)
- Affected files / versions / environment
- Any suggested mitigation

You can expect an initial acknowledgement as soon as practical. Please allow reasonable time for investigation and a fix before public disclosure.

## Security Considerations for This Project

### 1. Local execution & network access
- The Streamlit UI (`app.py`) is designed to run **locally** and processes images on your machine.
- The first run may download pretrained model weights from Hugging Face (`CompVis/ldm-super-resolution-4x-openimages`). In offline or restricted environments, pre-download weights and set `project.hf_cache_dir` in `configs/config.yaml`.

### 2. Untrusted input files
- Uploaded images and dataset files are untrusted input. Malformed image files can trigger parser bugs in underlying libraries.
- Run the tool in a virtual environment or isolated container/VM when processing untrusted data.
- Avoid running as Administrator/root.

### 3. Model & dependency supply chain
- Pin and review dependencies before production use. ML dependencies (`torch`, `Pillow`, `diffusers`, etc.) may receive security advisories.
- Verify model provenance and licenses before using downloaded weights. For higher assurance, pin a specific model revision/commit and keep a local cache.

### 4. Secrets and sensitive data
- Do **not** commit API tokens, credentials, private datasets, or personal images.
- Use environment variables or local configuration for secrets. Keep `.gitignore` rules intact.
- Outputs/checkpoints may contain derived data; review before sharing publicly.

### 5. Data privacy & legal compliance
- Ensure you have the right to process and distribute any images used for training, evaluation, or demos.
- Follow dataset licenses/terms (e.g., DIV2K, Set5/Set14, Urban100) and the upstream model license.

### 6. Safe defaults
- The default config uses local paths and synthetic data fallback.
- Generated datasets/outputs are ignored by git by default to reduce accidental data leakage.

## Disclosure Policy

We follow coordinated disclosure: once a fix or mitigation is available, we will document the issue and remediation guidance in the repository release/commit notes when appropriate.
