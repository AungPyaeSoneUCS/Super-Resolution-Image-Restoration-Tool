<div align="center">

# 🖼️ LDM-SR
### Super-Resolution & Image Restoration Tool

**Restore blurry, low-resolution images with Latent Diffusion — clean, modular, and ready to fine-tune.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Diffusers](https://img.shields.io/badge/%F0%9F%A4%97%20Diffusers-LDM--SR-FFD21E)](https://huggingface.co/CompVis/ldm-super-resolution-4x-openimages)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f.svg)](LICENSE)

[Overview](#-overview) · [Installation](#-installation-guide) · [Usage](#-usage) · [Requirements](#-requirements--why-they-are-needed) · [Security](#-security) · [License](#-license)

</div>

---

## 📌 Overview

**LDM-SR** is a complete, modular Python project for **4× super-resolution** and **real-world image restoration**, based on  
*High-Resolution Image Synthesis with Latent Diffusion Models* (Rombach et al., CVPR 2022) — [arXiv:2112.10752](https://arxiv.org/abs/2112.10752).

It wraps the pretrained [`CompVis/ldm-super-resolution-4x-openimages`](https://huggingface.co/CompVis/ldm-super-resolution-4x-openimages) pipeline and gives you an end-to-end workflow: **prepare data → evaluate baseline → fine-tune → cross-dataset benchmark → interactive UI**.

### Highlights

| | Feature | Details |
|---|---|---|
| 🔬 | **Faithful LDM-SR architecture** | Frozen f=4 VQ-VAE autoencoder ($\mathcal{E}, \mathcal{D}$) + conditional denoising U-Net ($\epsilon_\theta$) with LR conditioning via latent/channel concatenation (`cat([z_t, c_{LR}])`, 6 input channels). |
| 🧪 | **Two degradation modes** | `bicubic` (clean 4× downscale) and `bsr` (blur + noise + JPEG + 4× downscale) to simulate real-world / old-photo damage. |
| 🎯 | **Practical fine-tuning** | Train only the U-Net with $L_{LDM}=\|\epsilon-\epsilon_\theta(z_t,c_{LR},t)\|^2$; choose **LoRA** (low VRAM / Colab T4) or **full** fine-tuning. |
| 📊 | **Real SR metrics** | PSNR ↑, SSIM ↑, LPIPS ↓, optional FID ↓, plus average inference time — reported in a CSV comparison table. |
| 🖥️ | **Interactive web UI** | Streamlit app with before/after slider, DDIM step control, degradation simulator, live metrics, and PNG download. |
| ♻️ | **Reproducible & portable** | YAML config, seeded runs, auto device/dtype selection (CUDA / MPS / CPU), synthetic data fallback for instant smoke tests. |

---

## 🧠 How It Works

```mermaid
flowchart LR
    A[HR Image] --> B[Degrade: bicubic / BSR]
    B --> C[LR Image c_LR]
    A --> D[Frozen VQ-VAE Encoder E\nf = 4]
    D --> E[HR Latent z]
    E --> F[Add Noise → z_t]
    C --> G[Concat z_t , c_LR]
    F --> G
    G --> H[Conditional U-Net εθ\nDDIM Sampling]
    H --> I[Denoised Latent ẑ]
    I --> J[Frozen VQ-VAE Decoder D]
    J --> K[Restored 4× HR Image]
```

> The first-stage autoencoder is **always frozen**. Fine-tuning updates only the denoising U-Net (LoRA adapters or full weights).

---

## 📁 Project Structure

```text
.
├── configs/
│   └── config.yaml                 # Hyperparameters, paths, degradation settings
├── data/
│   ├── dataset_a/                  # Training/validation (e.g. DIV2K)
│   │   ├── train_hr/  train_lr/  val_hr/  val_lr/
│   └── dataset_b/                  # Cross-dataset test (e.g. Set5 / Set14 / Urban100)
│       ├── test_hr/   test_lr/
├── scripts/
│   ├── prepare_data.py             # Generate LR-HR pairs (bicubic 4x or BSR)
│   ├── baseline_eval.py            # Evaluate pretrained LDM-SR (before fine-tuning)
│   ├── train_finetune.py           # Fine-tune U-Net (frozen autoencoder), LoRA/full
│   └── evaluate_cross_dataset.py   # Benchmark Baseline vs. Fine-Tuned on Dataset B
├── src/
│   ├── dataset.py                  # PyTorch Dataset & DataLoader for LR-HR pairs
│   ├── model.py                    # Pretrained LDM-SR pipeline / VQ-VAE + U-Net wrapper
│   ├── metrics.py                  # PSNR, SSIM, LPIPS, optional FID
│   ├── evaluator.py                # Shared evaluation loop
│   └── utils.py                    # I/O, degradation, seeding, logging, helpers
├── outputs/
│   ├── checkpoints/                # best / last / epoch### checkpoints
│   ├── samples/                    # LR | Pred | HR comparison grids
│   └── metrics_report.csv          # Side-by-side benchmark table
├── app.py                          # Interactive Streamlit UI
├── requirements.txt
├── SECURITY.md
├── LICENSE
└── README.md
```

---

## 🧰 Requirements & Why They Are Needed

| Package | Why it is required |
|---|---|
| `torch` | Core tensor/runtime engine; runs the VQ-VAE, U-Net, DDIM sampling, and training loop on CPU/CUDA/MPS. |
| `torchvision` | Image transforms/utilities and pretrained feature extractors used for optional FID computation. |
| `diffusers` | Provides `LDMSuperResolutionPipeline`, `UNet2DModel`, `VQModel`, and `DDIMScheduler` used by the LDM-SR model. |
| `transformers` | Hugging Face model/config ecosystem dependency used by diffusers pipelines and model loading. |
| `accelerate` | Hugging Face runtime utilities for device/weight handling and stable model loading across environments. |
| `peft` | Parameter-Efficient Fine-Tuning (LoRA) so the U-Net can be fine-tuned on low-VRAM GPUs (e.g., Colab T4). |
| `kornia` | Required by modern `diffusers` guider imports; included to prevent import-time pipeline failures. |
| `lpips` | Perceptual image-quality metric (Learned Perceptual Image Patch Similarity), which better matches human judgment than pixel-only metrics. |
| `scikit-image` | Reference implementations for PSNR and SSIM metric calculations. |
| `scipy` | Numerical routines used by FID covariance/matrix-square-root computation. |
| `pillow` | Image loading, resizing, degradation (blur/JPEG), and saving outputs/grids. |
| `pyyaml` | Reads the central `configs/config.yaml` configuration. |
| `streamlit` | Powers the interactive local web UI for upload, restoration, comparison, and live metrics. |
| `pandas` | Builds and writes the metrics CSV report (`outputs/metrics_report.csv`). |
| `matplotlib` | Plotting support for analysis/visual reporting workflows. |
| `tqdm` | Progress bars for long-running preparation/evaluation steps. |
| `numpy` | Array math for image conversion, degradation simulation, and metric utilities. |

> **Python:** 3.10+ (tested on 3.14). **Hardware:** works on CPU, but a CUDA GPU is strongly recommended for practical DDIM sampling/fine-tuning.

---

## ⚙️ Installation Guide

### 1) Prerequisites

- Python **3.10+**
- `git`
- (Recommended) NVIDIA GPU + CUDA-compatible PyTorch build
- ~2 GB free disk for model weights/cache (first run downloads pretrained weights)

### 2) Clone the repository

```bash
git clone https://github.com/AungPyaeSoneUCS/Super-Resolution-Image-Restoration-Tool.git
cd Super-Resolution-Image-Restoration-Tool
```

### 3) Create and activate a virtual environment

**Windows (PowerShell)**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 4) Install PyTorch (match your hardware)

Install PyTorch first using the official selector: <https://pytorch.org/get-started/locally/>

Examples:

```bash
# CPU only
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# NVIDIA CUDA (example: CUDA 12.1 wheels)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### 5) Install project dependencies

```bash
pip install -r requirements.txt
```

### 6) (Optional) Enable faster GPU attention

```bash
pip install xformers
```

Then set in `configs/config.yaml`:

```yaml
project:
  enable_xformers: true
```

### 7) Verify the installation

```bash
python -c "import torch, diffusers, streamlit, lpips; print('OK', torch.__version__)"
```

> First model load downloads weights from Hugging Face (`CompVis/ldm-super-resolution-4x-openimages`). You can set `project.hf_cache_dir` in `configs/config.yaml` to control cache location.

### 8) Run the UI tests

Run the headless UI tests with:

```bash
python -m unittest discover -s tests -p "test_app.py" -v
```

The browser-level download test uses a fake restoration model and does not download model weights. Install its optional dependency and Chromium first:

```bash
python -m pip install -r requirements-browser-test.txt
python -m playwright install chromium
python -m unittest discover -s tests -p "test_browser_download.py" -v
```

---

## 🚀 Usage

### 1. Configure datasets (optional but recommended)

Edit `configs/config.yaml`:

```yaml
data:
  dataset_a:
    source_train_hr: D:/datasets/DIV2K/DIV2K_train_HR   # or null for synthetic demo
    source_val_hr:   D:/datasets/DIV2K/DIV2K_valid_HR
  dataset_b:
    source_test_hr:  D:/datasets/Set14/HR               # Set5 / Set14 / Urban100
  degradation:
    mode: bicubic   # bicubic | bsr
```

If sources are `null`, the built-in synthetic generator creates demo images so the full pipeline runs immediately.

### 2. Prepare LR/HR pairs

```bash
python scripts/prepare_data.py
```

Useful options:

```bash
python scripts/prepare_data.py --mode bsr --dataset both
python scripts/prepare_data.py --source-train-hr /data/DIV2K_train_HR --source-val-hr /data/DIV2K_valid_HR --source-test-hr /data/Set14/HR
```

### 3. Baseline evaluation (before fine-tuning)

```bash
python scripts/baseline_eval.py --steps 20 50 100
python scripts/baseline_eval.py --dataset b --split test --steps 50
```

### 4. Fine-tune the U-Net (VQ-VAE frozen)

```bash
# LoRA (recommended for 8–16 GB VRAM / Colab T4)
python scripts/train_finetune.py --mode lora --epochs 10 --lr 1e-4

# Full U-Net fine-tuning (more VRAM)
python scripts/train_finetune.py --mode full --epochs 5 --lr 2e-5

# Resume / initialize from a checkpoint
python scripts/train_finetune.py --resume outputs/checkpoints/best --epochs 5
```

### 5. Cross-dataset benchmark (Baseline vs. Fine-Tuned)

```bash
python scripts/evaluate_cross_dataset.py --checkpoint outputs/checkpoints/best
python scripts/evaluate_cross_dataset.py --steps 20 50 100 --compute-fid
```

This writes `outputs/metrics_report.csv`:

| Dataset | Model | Sampling Steps | PSNR | SSIM | LPIPS | Avg Inference Time (s) |
|---|---|---:|---:|---:|---:|---:|
| Dataset B (test) | Pretrained Baseline | 50 | ... | ... | ... | ... |
| Dataset B (test) | Fine-Tuned | 50 | ... | ... | ... | ... |

### 6. Launch the web UI

```bash
streamlit run app.py
```

Open the local URL shown in the terminal (usually `http://localhost:8501`).

**UI workflow:** (1) upload one LR/blurry image and review its filename, format, dimensions, and size; (2) restore it with the selected model and sampling options; (3) compare the original and restored previews, inspect output dimensions/PNG size, and download the restored image. The sidebar keeps the `20`, `50`, and `100` DDIM presets visible and offers a custom count from `1` to `1,000`, along with model/checkpoint selection, output scale, degradation simulation (`bicubic`/`bsr`), and side-by-side or interactive comparison. An optional ground-truth upload enables live PSNR/SSIM/LPIPS metrics and inference time.

---

## ⚡ Quick Smoke Test (no datasets needed)

```bash
python scripts/prepare_data.py --num-train 2 --num-val 1 --num-test-b 1
python scripts/baseline_eval.py --steps 20 --num-samples 1
python scripts/train_finetune.py --epochs 1 --val-samples 1
python scripts/evaluate_cross_dataset.py --steps 20 --num-samples 1
streamlit run app.py
```

> **CPU note:** diffusion sampling is slow on CPU (~10s/image at 20 steps for 64×64→256×256 on a typical CPU). Use a CUDA GPU for practical runs; fp16/attention slicing are enabled automatically when available.

---

## 📦 Outputs

| Path | Description |
|---|---|
| `outputs/checkpoints/` | `best/`, `last/`, `epoch###/` (LoRA adapter or full U-Net weights + metadata) |
| `outputs/samples/` | `LR | Pred | HR` comparison grids |
| `outputs/metrics_report.csv` | Benchmark table (Dataset / Model / Steps / PSNR / SSIM / LPIPS / Avg Inference Time) |
| `outputs/metrics/fid_scores.json` | Optional FID scores (when enabled) |
| `outputs/train_log.csv` | Per-epoch training/validation log |

---

## 🔒 Security

Please read [SECURITY.md](SECURITY.md) for the full policy. Key points:

- **Local-first by default.** The Streamlit app runs locally and processes uploaded images on your machine.
- **No secrets in the repo.** Do not commit API tokens, private datasets, or credentials. Use environment variables / local HF cache settings if needed.
- **Model supply chain.** Pretrained weights are downloaded from Hugging Face on first use. Verify the model source (`CompVis/ldm-super-resolution-4x-openimages`) and pin/record revisions for reproducible or sensitive environments.
- **Untrusted inputs.** Treat uploaded images and external datasets as untrusted files. The app performs basic image loading/resizing; run it in an isolated environment when processing untrusted data.
- **Dependency hygiene.** Use a virtual environment, keep dependencies updated, and review advisories for ML/runtime packages (`torch`, `Pillow`, etc.).
- **Data & license compliance.** Ensure you have rights to use any training/test images (DIV2K/Set14/Urban100/etc.) and follow their licenses.

To report a vulnerability, please use the private reporting guidance in [SECURITY.md](SECURITY.md) (or open a private security advisory on GitHub).

---

## 📄 License

This project is released under the **MIT License** — see [LICENSE](LICENSE).

**Upstream model notice:** the default pretrained model [`CompVis/ldm-super-resolution-4x-openimages`](https://huggingface.co/CompVis/ldm-super-resolution-4x-openimages) is distributed under its own upstream license (Apache-2.0 on Hugging Face at the time of writing). Review and comply with the model/license terms before commercial or redistributed use.

---

## 🙏 Acknowledgements

- Rombach et al., *High-Resolution Image Synthesis with Latent Diffusion Models* (CVPR 2022) — [paper](https://arxiv.org/abs/2112.10752)
- CompVis / Hugging Face Diffusers LDM-SR weights — [model card](https://huggingface.co/CompVis/ldm-super-resolution-4x-openimages)
- LPIPS metric — Zhang et al., *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric* (CVPR 2018)

---

<div align="center">
  <sub>Built for reproducible super-resolution experiments and practical image restoration.</sub>
</div>
