# LDM-SR Super-Resolution & Image Restoration Tool

A complete, modular Python project for 4× super-resolution and real-world image restoration based on **High-Resolution Image Synthesis with Latent Diffusion Models** (Rombach et al., CVPR 2022, [arXiv:2112.10752](https://arxiv.org/abs/2112.10752)).

The tool uses the pretrained [`CompVis/ldm-super-resolution-4x-openimages`](https://huggingface.co/CompVis/ldm-super-resolution-4x-openimages) pipeline: a **frozen** first-stage VQ-VAE autoencoder ($\mathcal{E}, \mathcal{D}$, downsampling factor $f=4$) and a **conditional denoising U-Net** ($\epsilon_\theta$) trained with latent diffusion noise-prediction MSE. Low-resolution conditioning is provided by channel concatenation (`cat([z_t, c_lr])`, 6 input channels), followed by DDIM sampling and decoding with the frozen VQ-VAE decoder.

## Project Layout

```text
.
├── configs/
│   └── config.yaml               # Hyperparameters, paths, degradation settings
├── data/
│   ├── dataset_a/                # Training/validation (e.g. DIV2K)
│   │   ├── train_hr/  train_lr/  val_hr/  val_lr/
│   └── dataset_b/                # Cross-dataset test (e.g. Set5 / Set14 / Urban100)
│       ├── test_hr/   test_lr/
├── scripts/
│   ├── prepare_data.py           # Generates LR-HR pairs (bicubic 4x + optional BSR degradations)
│   ├── baseline_eval.py          # Evaluates pretrained LDM-SR before fine-tuning
│   ├── train_finetune.py         # Fine-tunes U-Net (frozen autoencoder), LoRA or full
│   └── evaluate_cross_dataset.py # Benchmarks Baseline vs. Fine-tuned on Dataset B
├── src/
│   ├── dataset.py                # PyTorch Dataset & DataLoader for LR-HR pairs
│   ├── model.py                  # Pretrained LDM-SR pipeline / VQ-VAE + U-Net wrapper
│   ├── metrics.py                # PSNR, SSIM, LPIPS, optional FID
│   ├── evaluator.py              # Shared evaluation loop
│   └── utils.py                  # Image conversions, degradation, seeding, logging
├── outputs/
│   ├── checkpoints/              # best / last / epoch### checkpoints
│   ├── samples/                  # LR | Pred | HR comparison grids
│   ├── metrics_report.csv        # Side-by-side benchmark table
│   └── train_log.csv             # Per-epoch loss / validation metrics
├── app.py                        # Interactive Streamlit UI
└── requirements.txt
```

## 1. Installation

Python 3.10+ is required. Install PyTorch matching your hardware first ([pytorch.org/get-started](https://pytorch.org/get-started/locally/)), then:

```bash
pip install -r requirements.txt
```

Optional for faster GPU attention on NVIDIA cards: `pip install xformers` and set `project.enable_xformers: true` in `config.yaml`.

The pretrained weights (~340 MB fp16 / ~675 MB fp32) are downloaded automatically from Hugging Face on first use. Set `project.hf_cache_dir` in `config.yaml` to control the cache location.

## 2. Configure Your Datasets

Edit `configs/config.yaml`:

```yaml
data:
  dataset_a:
    source_train_hr: /path/to/DIV2K_train_HR   # real HR source images
    source_val_hr:   /path/to/DIV2K_valid_HR
    hr_size: 256                               # 256 -> 64 LR, or 512 -> 128 LR
  dataset_b:
    source_test_hr:  /path/to/Set14/HR          # e.g. Set5, Set14, Urban100
  degradation:
    mode: bicubic                              # bicubic | bsr
```

If `source_*_hr` is left as `null`, the built-in **synthetic image generator** creates structured dummy images so the entire pipeline can be tested immediately without downloading any dataset.

**Degradation modes:**
- `bicubic`: clean 4× bicubic downsampling (`64×64 → 256×256` or `128×128 → 512×512`), optional JPEG quality.
- `bsr`: random Gaussian blur, additive Gaussian noise, and JPEG compression prior to 4× downsampling — simulates real-world / degraded old photos.

## 3. Prepare Data

```bash
# Default mode from config.yaml, both Dataset A and Dataset B
python scripts/prepare_data.py

# Real-world degradation mode
python scripts/prepare_data.py --mode bsr --dataset both

# Using downloaded DIV2K / Set14 images (override CLI or set paths in config.yaml)
python scripts/prepare_data.py \
    --source-train-hr /data/DIV2K_train_HR \
    --source-val-hr   /data/DIV2K_valid_HR \
    --source-test-hr  /data/Set14/HR \
    --num-train 200 --num-val 10 --num-test-b 14
```

Matching `lr/` and `hr/` PNG pairs share the same filename stem.

## 4. Baseline Evaluation (before fine-tuning)

```bash
python scripts/baseline_eval.py --steps 20 50 100
python scripts/baseline_eval.py --dataset b --split test --steps 50
```

Results are appended/deduplicated in `outputs/metrics_report.csv`, and `LR | Pred | HR` comparison grids are saved in `outputs/samples/`.

## 5. Fine-Tune the Conditional U-Net

The VQ-VAE autoencoder ($\mathcal{E}, \mathcal{D}$) is always frozen; only $\epsilon_\theta$ is updated with $L_{LDM} = \|\epsilon - \epsilon_\theta(z_t, c_{LR}, t)\|^2$.

```bash
# LoRA fine-tuning (recommended for 8-16 GB VRAM / Google Colab T4)
python scripts/train_finetune.py --mode lora --epochs 10 --lr 1e-4

# Full U-Net fine-tuning (requires more VRAM)
python scripts/train_finetune.py --mode full --epochs 5 --lr 2e-5

# Resume or initialize from a checkpoint
python scripts/train_finetune.py --resume outputs/checkpoints/best --epochs 5
```

LoRA settings (`lora_r`, `lora_alpha`, `lora_dropout`, `lora_target_modules`), batch size, AMP, validation interval, and checkpoint selection metric (`select_metric: psnr | lpips`) are configured in `config.yaml` or overridden via CLI. Each epoch logs loss to `outputs/train_log.csv`, saves validation sample grids, and writes checkpoints to `outputs/checkpoints/` (`best`, `last`, `epoch###`).

## 6. Cross-Dataset Testing (Dataset B)

```bash
python scripts/evaluate_cross_dataset.py --checkpoint outputs/checkpoints/best

# Specific sampling steps / optional FID (requires >= fid_min_samples images)
python scripts/evaluate_cross_dataset.py --steps 20 50 100 --compute-fid
```

This benchmarks **Pretrained Baseline** vs. **Fine-Tuned** on `data/dataset_b/test_lr` + `test_hr` and writes `outputs/metrics_report.csv`:

| Dataset | Model | Sampling Steps | PSNR | SSIM | LPIPS | Avg Inference Time (s) |
| --- | --- | --- | --- | --- | --- | --- |

- **PSNR** (dB) ↑, **SSIM** (0–1) ↑, **LPIPS** ↓ (AlexNet perceptual distance), **FID** ↓ (optional, saved separately in `outputs/metrics/fid_scores.json`; uses a frozen ImageNet ResNet-18 by default, or Inception-v3 via `eval.fid_feature_extractor: inception`).

## 7. Interactive Streamlit Web UI

```bash
streamlit run app.py
```

Features:
- Upload `.png` / `.jpg` low-resolution or blurry images.
- Choose **Pretrained Baseline** or a **Fine-Tuned Checkpoint**, DDIM steps (`20`, `50`, `100`), eta, and seed.
- Toggle the **degradation simulator** (`bicubic` / `bsr`) to blur/downscale a clean image in real time and restore it.
- Side-by-side or interactive curtain-slider **Before / After** comparison.
- Optionally upload a **Ground Truth (HR)** image to display live **PSNR, SSIM, LPIPS** and inference time, and download the restored PNG.

## Hardware & Performance Notes

- `project.device: auto` selects `cuda`, `mps`, or `cpu`. `project.precision: auto` uses fp16 on CUDA and fp32 on CPU/MPS (fp16 ops are unreliable on CPU).
- On GPU, memory-efficient attention (xFormers if installed, otherwise attention slicing) is enabled; gradient checkpointing can be turned on via `train.gradient_checkpointing: true`.
- DDIM step count controls the quality/runtime trade-off: `20` (fast), `50` (balanced), `100` (highest detail). Diffusion inference on CPU is slow — start with `--steps 20 --num-samples 1` for smoke tests.
- All RNGs are seeded via `project.seed` for reproducible data generation and evaluation.

## Quick Smoke Test (no datasets needed)

```bash
python scripts/prepare_data.py --num-train 2 --num-val 1 --num-test-b 1
python scripts/baseline_eval.py --steps 20 --num-samples 1
python scripts/train_finetune.py --epochs 1 --val-samples 1
python scripts/evaluate_cross_dataset.py --steps 20 --num-samples 1
streamlit run app.py
```
