"""Prepare LR/HR paired datasets for Dataset A (train/val) and Dataset B (test).

Usage:
    python scripts/prepare_data.py
    python scripts/prepare_data.py --mode bsr --dataset both
    python scripts/prepare_data.py --source-train-hr /path/to/DIV2K_train_HR \
                                   --source-val-hr /path/to/DIV2K_valid_HR
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image

from src.utils import (
    PROJECT_ROOT,
    degrade_image,
    generate_synthetic_hr,
    get_logger,
    list_images,
    load_config,
    resolve_path,
    set_seed,
)

LOGGER = get_logger("prepare_data")


def center_crop_square(img: Image.Image) -> Image.Image:
    """Center-crop an image to a square, then resize to the target HR size."""
    w, h = img.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    return img.crop((left, top, left + side, top + side))


def clean_dir(directory: Path) -> None:
    """Remove old image files so stale pairs never mix with fresh ones."""
    directory.mkdir(parents=True, exist_ok=True)
    for p in directory.iterdir():
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}:
            p.unlink()


def prepare_split(
    source_dir: Path | None,
    hr_dir: Path,
    lr_dir: Path,
    hr_size: int,
    scale: int,
    mode: str,
    degradation_cfg: dict,
    max_images: int | None,
    synthetic: bool,
    seed: int,
    force: bool = False,
) -> int:
    """Build one HR/LR folder pair from real sources or the synthetic generator."""
    lr_size = hr_size // scale
    clean_dir(hr_dir)
    clean_dir(lr_dir)

    sources = list_images(source_dir) if source_dir is not None else []
    if sources:
        if max_images is not None:
            sources = sources[:max_images]
        LOGGER.info("Using %d source HR images from %s", len(sources), source_dir)
    elif synthetic:
        count = max_images or 1
        LOGGER.info("No source images provided; generating %d synthetic HR images (%dx%d)", count, hr_size, hr_size)
    else:
        LOGGER.warning("No images available for %s (synthetic disabled); skipping", hr_dir)
        return 0

    n = len(sources) if sources else (max_images or 1)
    for i in range(n):
        if sources:
            with Image.open(sources[i]) as im:
                hr = center_crop_square(im.convert("RGB")).resize((hr_size, hr_size), Image.Resampling.LANCZOS)
        else:
            hr = generate_synthetic_hr(hr_size, index=i, seed=seed + i)

        lr = degrade_image(
            hr,
            scale=scale,
            mode=mode,
            degradation_cfg=degradation_cfg,
            seed=seed + 10000 + i,
        )
        stem = sources[i].stem if sources else f"{i + 1:04d}"
        hr.save(hr_dir / f"{stem}.png")
        lr.save(lr_dir / f"{stem}.png")

    LOGGER.info("Wrote %d pairs: HR %s (%dx%d) | LR %s (%dx%d)", n, hr_dir, hr_size, hr_size, lr_dir, lr_size, lr_size)
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate LR/HR pairs for Dataset A and Dataset B.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--mode", choices=["bicubic", "bsr"], default=None, help="Override degradation mode")
    parser.add_argument("--dataset", choices=["a", "b", "both"], default="both", help="Which dataset(s) to prepare")
    parser.add_argument("--source-train-hr", type=str, default=None, help="Directory of HR images for train")
    parser.add_argument("--source-val-hr", type=str, default=None, help="Directory of HR images for val")
    parser.add_argument("--source-test-hr", type=str, default=None, help="Directory of HR images for Dataset B test")
    parser.add_argument("--num-train", type=int, default=None, help="Max number of train images")
    parser.add_argument("--num-val", type=int, default=None, help="Max number of val images")
    parser.add_argument("--num-test-b", type=int, default=None, help="Max number of Dataset B test images")
    parser.add_argument("--force", action="store_true", help="Explicitly clear existing pairs (always enabled to avoid stale pairs)")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = args.seed if args.seed is not None else int(cfg["project"].get("seed", 42))
    set_seed(seed)
    mode = (args.mode or cfg["data"]["degradation"]["mode"]).lower()
    deg_cfg = cfg["data"]["degradation"]
    synth_cfg = cfg["data"].get("synthetic", {})
    synthetic = bool(synth_cfg.get("enabled", True))

    if args.dataset in {"a", "both"}:
        a = cfg["data"]["dataset_a"]
        hr_size = int(a["hr_size"])
        scale = int(a.get("lr_scale", 4))
        prepare_split(
            source_dir=resolve_path(args.source_train_hr or a.get("source_train_hr")),
            hr_dir=resolve_path(a["train_hr"]),  # type: ignore[arg-type]
            lr_dir=resolve_path(a["train_lr"]),  # type: ignore[arg-type]
            hr_size=hr_size,
            scale=scale,
            mode=mode,
            degradation_cfg=deg_cfg,
            max_images=args.num_train or synth_cfg.get("num_train"),
            synthetic=synthetic,
            seed=seed + 1,
            force=args.force,
        )
        prepare_split(
            source_dir=resolve_path(args.source_val_hr or a.get("source_val_hr")),
            hr_dir=resolve_path(a["val_hr"]),  # type: ignore[arg-type]
            lr_dir=resolve_path(a["val_lr"]),  # type: ignore[arg-type]
            hr_size=hr_size,
            scale=scale,
            mode=mode,
            degradation_cfg=deg_cfg,
            max_images=args.num_val or synth_cfg.get("num_val"),
            synthetic=synthetic,
            seed=seed + 2,
            force=args.force,
        )

    if args.dataset in {"b", "both"}:
        b = cfg["data"]["dataset_b"]
        hr_size = int(b["hr_size"])
        scale = int(b.get("lr_scale", 4))
        prepare_split(
            source_dir=resolve_path(args.source_test_hr or b.get("source_test_hr")),
            hr_dir=resolve_path(b["test_hr"]),  # type: ignore[arg-type]
            lr_dir=resolve_path(b["test_lr"]),  # type: ignore[arg-type]
            hr_size=hr_size,
            scale=scale,
            mode=mode,
            degradation_cfg=deg_cfg,
            max_images=args.num_test_b or synth_cfg.get("num_test_b"),
            synthetic=synthetic,
            seed=seed + 3,
            force=args.force,
        )

    LOGGER.info("Data preparation complete (degradation mode: %s).", mode)


if __name__ == "__main__":
    main()
