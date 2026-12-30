"""Shared utilities: config, seeding, device/dtype, image I/O, degradation, logging."""

from __future__ import annotations

import io
import logging
import math
import random
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw, ImageFilter, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent

METRIC_COLUMNS = [
    "Dataset",
    "Model",
    "Sampling Steps",
    "PSNR",
    "SSIM",
    "LPIPS",
    "Avg Inference Time (s)",
]


# --------------------------------------------------------------------------- #
# Configuration, logging, reproducibility
# --------------------------------------------------------------------------- #
def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load a YAML configuration file (defaults to configs/config.yaml)."""
    cfg_path = resolve_path(path) if path is not None else PROJECT_ROOT / "configs" / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"Config must be a mapping: {cfg_path}")
    return cfg


def resolve_path(path: str | Path | None) -> Path | None:
    """Resolve relative paths against the project root directory."""
    if path is None:
        return None
    p = Path(path).expanduser()
    return p if p.is_absolute() else PROJECT_ROOT / p


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.use_deterministic_algorithms(False)  # speed over strict determinism
    except RuntimeError:
        pass


def get_device(preference: str = "auto") -> torch.device:
    """Select cuda, mps or cpu."""
    pref = str(preference).lower()
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if pref == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    if pref == "mps" and not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
        raise RuntimeError("MPS requested but not available")
    if pref not in {"cuda", "mps", "cpu"}:
        raise ValueError(f"Unknown device preference: {preference}")
    return torch.device(pref)


def resolve_dtype(device: torch.device, preference: str = "auto") -> torch.dtype:
    """fp16 on CUDA when requested/auto; fp32 on CPU and MPS for stability."""
    pref = str(preference).lower()
    if pref == "fp16" and device.type != "cuda":
        return torch.float32
    if pref in {"auto", "fp16"} and device.type == "cuda":
        return torch.float16
    if pref == "bf16" and device.type == "cuda":
        return torch.bfloat16
    return torch.float32


def get_logger(name: str, log_file: str | Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Create a logger with a concise console format and optional file sink."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
        stream = logging.StreamHandler()
        stream.setFormatter(fmt)
        logger.addHandler(stream)
    if log_file is not None:
        log_path = resolve_path(log_file)
        assert log_path is not None
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if not any(isinstance(h, logging.FileHandler) and Path(h.baseFilename) == log_path for h in logger.handlers):
            fh = logging.FileHandler(log_path, encoding="utf-8")
            fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s"))
            logger.addHandler(fh)
    return logger


# --------------------------------------------------------------------------- #
# Image conversions and visualization
# --------------------------------------------------------------------------- #
def ensure_rgb(image: Image.Image) -> Image.Image:
    """Convert any PIL image (RGBA, L, palette, ...) to RGB."""
    return image.convert("RGB")


def to_pil(image: Image.Image | np.ndarray | torch.Tensor) -> Image.Image:
    """Convert PIL / HWC numpy / CHW or HWC torch tensor ([-1, 1] or [0, 1]) to RGB PIL."""
    if isinstance(image, Image.Image):
        return ensure_rgb(image)
    if isinstance(image, torch.Tensor):
        arr = image.detach().cpu().float()
        if arr.ndim == 4:
            arr = arr[0]
        if arr.ndim == 3 and arr.shape[0] in {1, 3, 4}:
            arr = arr.permute(1, 2, 0)
        arr = arr.numpy()
    else:
        arr = np.asarray(image)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    if arr.min() < 0.0:
        arr = arr * 0.5 + 0.5
    arr = np.clip(arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def pil_to_tensor(image: Image.Image, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """RGB PIL -> (1, 3, H, W) tensor scaled to [-1, 1] (LDM conditioning convention)."""
    arr = np.asarray(ensure_rgb(image), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
    return tensor.to(device=device, dtype=dtype)


def tensor_to_numpy_rgb(tensor: torch.Tensor) -> np.ndarray:
    """(1/3, 3, H, W) tensor in [-1, 1] -> HWC uint8 numpy array."""
    arr = tensor.detach().cpu().float()
    if arr.ndim == 4:
        arr = arr[0]
    arr = arr.permute(1, 2, 0).numpy() * 0.5 + 0.5
    return (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)


def save_comparison_grid(
    items: Sequence[tuple[str, Image.Image]],
    path: str | Path,
    tile_size: int = 256,
) -> Path:
    """Save a labeled horizontal grid (e.g. LR | Pred | HR) as a PNG."""
    out = resolve_path(path)
    assert out is not None
    out.parent.mkdir(parents=True, exist_ok=True)
    header = 28
    tiles = []
    for label, img in items:
        rgb = ensure_rgb(img)
        # Preserve aspect ratio inside a tile_size x tile_size box.
        scale = min(tile_size / rgb.width, tile_size / rgb.height)
        resized = rgb.resize((max(1, round(rgb.width * scale)), max(1, round(rgb.height * scale))), Image.Resampling.LANCZOS)
        tile = Image.new("RGB", (tile_size, tile_size), (24, 24, 28))
        tile.paste(resized, ((tile_size - resized.width) // 2, (tile_size - resized.height) // 2))
        tiles.append((label, tile))
    canvas = Image.new("RGB", (tile_size * len(tiles), tile_size + header), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    for i, (label, tile) in enumerate(tiles):
        x = i * tile_size
        draw.text((x + 8, 6), label, fill=(240, 240, 245), font=font)
        canvas.paste(tile, (x, header))
    canvas.save(out)
    return out


# --------------------------------------------------------------------------- #
# I/O helpers
# --------------------------------------------------------------------------- #
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def list_images(directory: str | Path) -> list[Path]:
    """Return sorted image paths in a directory (non-recursive)."""
    root = resolve_path(directory)
    if root is None or not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def find_image_pairs(lr_dir: str | Path, hr_dir: str | Path) -> list[tuple[Path, Path]]:
    """Match LR and HR files by stem (filename without extension)."""
    lr_map = {p.stem: p for p in list_images(lr_dir)}
    hr_map = {p.stem: p for p in list_images(hr_dir)}
    common = sorted(set(lr_map) & set(hr_map))
    return [(lr_map[k], hr_map[k]) for k in common]


def write_metrics_rows(rows: Iterable[dict[str, Any]], csv_path: str | Path) -> Path:
    """Append/dedup metric rows with a stable column order."""
    import pandas as pd

    out = resolve_path(csv_path)
    assert out is not None
    out.parent.mkdir(parents=True, exist_ok=True)
    keys = ["Dataset", "Model", "Sampling Steps"]
    new_df = pd.DataFrame(list(rows), columns=METRIC_COLUMNS)
    if out.exists():
        old_df = pd.read_csv(out)
        for col in METRIC_COLUMNS:
            if col not in old_df.columns:
                old_df[col] = np.nan
        old_df = old_df[~old_df[keys].apply(tuple, axis=1).isin(new_df[keys].apply(tuple, axis=1))]
        combined = pd.concat([old_df[METRIC_COLUMNS], new_df], ignore_index=True)
    else:
        combined = new_df
    combined.to_csv(out, index=False)
    return out


def list_checkpoints(outputs_dir: str | Path | None = None) -> list[Path]:
    """Find LoRA / full U-Net checkpoints under outputs/checkpoints."""
    root = resolve_path(outputs_dir) or (PROJECT_ROOT / "outputs" / "checkpoints")
    if not root.is_dir():
        return []
    found = []
    for p in sorted(root.iterdir()):
        if p.is_dir() and ((p / "adapter_config.json").exists() or (p / "unet" / "config.json").exists()):
            found.append(p)
    return found


# --------------------------------------------------------------------------- #
# Degradation simulation (shared by prepare_data.py and app.py)
# --------------------------------------------------------------------------- #
def _random_blur(img: Image.Image, cfg: dict[str, Any], rng: np.random.Generator) -> Image.Image:
    k_min, k_max = cfg.get("blur_kernel_range", [3, 7])
    s_min, s_max = cfg.get("blur_sigma_range", [0.5, 2.0])
    kernel = int(rng.integers(int(k_min), int(k_max) + 1))
    sigma = float(rng.uniform(s_min, s_max))
    # Blur radius scales mildly with the sampled kernel size.
    return img.filter(ImageFilter.GaussianBlur(radius=sigma * (kernel / 5.0)))


def _random_noise(img: Image.Image, cfg: dict[str, Any], rng: np.random.Generator) -> Image.Image:
    lo, hi = cfg.get("noise_std_range", [0.0, 0.03])
    std = float(rng.uniform(lo, hi))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.clip(arr + rng.normal(0.0, std, arr.shape).astype(np.float32), 0.0, 1.0)
    return Image.fromarray((arr * 255.0).round().astype(np.uint8), "RGB")


def _random_jpeg(img: Image.Image, cfg: dict[str, Any], rng: np.random.Generator) -> Image.Image:
    lo, hi = cfg.get("jpeg_quality_range", [60, 95])
    quality = int(rng.integers(int(lo), int(hi) + 1))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return ensure_rgb(Image.open(buf))


def degrade_image(
    hr: Image.Image,
    scale: int,
    mode: str = "bicubic",
    degradation_cfg: dict[str, Any] | None = None,
    seed: int | None = None,
) -> Image.Image:
    """Generate a low-resolution degraded image from a high-resolution one.

    - ``bicubic``: clean 4x downsampling (optionally + JPEG).
    - ``bsr``: random Gaussian blur, additive noise and JPEG compression,
      followed by 4x downsampling to simulate real-world / old photo decay.
    """
    cfg = degradation_cfg or {}
    rng = np.random.default_rng(seed)
    img = ensure_rgb(hr)
    mode = mode.lower()

    if mode == "bsr":
        bsr_cfg = cfg.get("bsr", {})
        if rng.random() < float(bsr_cfg.get("blur_prob", 0.6)):
            img = _random_blur(img, bsr_cfg, rng)
        if rng.random() < float(bsr_cfg.get("noise_prob", 0.5)):
            img = _random_noise(img, bsr_cfg, rng)
        if rng.random() < float(bsr_cfg.get("jpeg_prob", 0.5)):
            img = _random_jpeg(img, bsr_cfg, rng)
    elif mode != "bicubic":
        raise ValueError(f"Unsupported degradation mode: {mode}")

    bicubic_cfg = cfg.get("bicubic", {})
    interp_name = str(bicubic_cfg.get("interpolation", "bicubic")).lower()
    interp = {
        "bicubic": Image.Resampling.BICUBIC,
        "lanczos": Image.Resampling.LANCZOS,
        "bilinear": Image.Resampling.BILINEAR,
    }.get(interp_name, Image.Resampling.BICUBIC)
    lr_w = max(1, img.width // scale)
    lr_h = max(1, img.height // scale)
    lr = img.resize((lr_w, lr_h), resample=interp)

    jpeg_q = bicubic_cfg.get("jpeg_quality") if mode == "bicubic" else None
    if jpeg_q is not None:
        buf = io.BytesIO()
        lr.save(buf, format="JPEG", quality=int(jpeg_q))
        buf.seek(0)
        lr = ensure_rgb(Image.open(buf))
    return lr


# --------------------------------------------------------------------------- #
# Synthetic / dummy dataset generator (pipeline smoke-test fallback)
# --------------------------------------------------------------------------- #
def generate_synthetic_hr(size: int, index: int, seed: int | None = None) -> Image.Image:
    """Create a varied, structured synthetic RGB image for immediate testing."""
    rng = np.random.default_rng(seed if seed is not None else 1000 + index)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)

    base_hue = rng.uniform(0, 360)
    c1 = np.array(Image.new("HSV", (1, 1), (int(base_hue), 160, 210)).convert("RGB"))[0, 0].astype(np.float32) / 255.0
    c2 = np.array(Image.new("HSV", (1, 1), (int((base_hue + 85) % 360), 180, 235)).convert("RGB"))[0, 0].astype(np.float32) / 255.0
    freq_x = float(rng.uniform(2.0, 9.0))
    freq_y = float(rng.uniform(2.0, 9.0))
    phase = float(rng.uniform(0, 2 * math.pi))
    wave = 0.5 + 0.5 * np.sin(2 * math.pi * (freq_x * x + freq_y * y) + phase)
    grad = (x + y) * 0.5
    blend = np.clip(0.65 * wave + 0.35 * grad, 0, 1)[..., None]
    arr = c1 * (1.0 - blend) + c2 * blend

    # Add fine-grained texture so restoration has high-frequency detail to recover.
    texture = rng.normal(0.0, 0.03, (size, size, 1)).astype(np.float32)
    arr = np.clip(arr + texture, 0.0, 1.0)
    img = Image.fromarray((arr * 255.0).astype(np.uint8), "RGB")

    draw = ImageDraw.Draw(img)
    palette = [
        (int(rng.integers(40, 220)), int(rng.integers(40, 220)), int(rng.integers(40, 220)))
        for _ in range(4)
    ]
    for k in range(int(rng.integers(3, 7))):
        cx, cy = rng.uniform(0.1, 0.9) * size, rng.uniform(0.1, 0.9) * size
        r = rng.uniform(0.04, 0.18) * size
        color = palette[k % len(palette)]
        if k % 2 == 0:
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=color, width=max(2, size // 90))
        else:
            draw.rectangle((cx - r, cy - r * 0.6, cx + r, cy + r * 0.6), outline=color, width=max(2, size // 90))
    return img
