"""Shared evaluation routine used by baseline, fine-tuning validation, and cross-dataset scripts."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.metrics import compute_pair_metrics, summarize_metrics
from src.model import LDMSRModel
from src.utils import save_comparison_grid, to_pil


@dataclass
class EvalResult:
    """Aggregated metrics for one (dataset, model, sampling-steps) run."""

    dataset: str
    model: str
    steps: int
    psnr: float
    ssim: float
    lpips: float | None
    avg_inference_time: float
    num_images: int
    hr_images: list[Image.Image]
    pred_images: list[Image.Image]

    def to_csv_row(self) -> dict[str, Any]:
        return {
            "Dataset": self.dataset,
            "Model": self.model,
            "Sampling Steps": self.steps,
            "PSNR": round(self.psnr, 4),
            "SSIM": round(self.ssim, 5),
            "LPIPS": round(self.lpips, 5) if self.lpips is not None else "",
            "Avg Inference Time (s)": round(self.avg_inference_time, 4),
        }


@torch.no_grad()
def evaluate_model(
    model: LDMSRModel,
    loader: DataLoader,
    steps: int,
    dataset_label: str,
    model_label: str,
    eta: float = 0.0,
    num_samples: int | None = None,
    compute_lpips: bool = True,
    save_grid_path: str | Path | None = None,
    grid_tile_size: int = 256,
    seed: int | None = None,
    use_amp: bool = False,
) -> EvalResult:
    """Restore every (or first ``num_samples``) LR images and score against HR."""
    per_image: list[dict[str, float]] = []
    times: list[float] = []
    grid_items: list[tuple[str, Image.Image]] = []
    hr_images: list[Image.Image] = []
    pred_images: list[Image.Image] = []
    amp_dtype = torch.float16 if model.device.type == "cuda" else torch.float32

    for batch_idx, batch in enumerate(loader):
        lr_batch = batch["lr"].to(model.device, dtype=model.dtype)
        hr_batch = batch["hr"]
        for in_batch_idx in range(lr_batch.shape[0]):
            idx = batch_idx * lr_batch.shape[0] + in_batch_idx
            if num_samples is not None and idx >= num_samples:
                break
            lr = lr_batch[in_batch_idx : in_batch_idx + 1]
            hr_pil = to_pil(hr_batch[in_batch_idx : in_batch_idx + 1])

            generator = None
            if seed is not None:
                generator = torch.Generator(device=model.device).manual_seed(seed + idx)

            start = time.perf_counter()
            with torch.autocast(device_type=model.device.type, dtype=amp_dtype, enabled=use_amp and amp_dtype != torch.float32):
                pred_pil = model.restore(lr, num_inference_steps=steps, eta=eta, generator=generator)[0]
            times.append(time.perf_counter() - start)

            scores = compute_pair_metrics(hr_pil, pred_pil, with_lpips=compute_lpips, lpips_device="cpu")
            per_image.append(scores)
            hr_images.append(hr_pil)
            pred_images.append(pred_pil)

            if idx == 0:
                lr_pil = to_pil(lr)
                grid_items = [
                    (f"LR {lr_pil.width}x{lr_pil.height}", lr_pil),
                    (f"{model_label} ({steps} steps)", pred_pil),
                    (f"HR {hr_pil.width}x{hr_pil.height}", hr_pil),
                ]
        if num_samples is not None and len(per_image) >= num_samples:
            break

    summary = summarize_metrics(per_image)
    if save_grid_path is not None and grid_items:
        save_comparison_grid(grid_items, save_grid_path, tile_size=grid_tile_size)

    return EvalResult(
        dataset=dataset_label,
        model=model_label,
        steps=int(steps),
        psnr=summary.get("psnr", float("nan")),
        ssim=summary.get("ssim", float("nan")),
        lpips=summary.get("lpips"),
        avg_inference_time=sum(times) / max(1, len(times)),
        num_images=len(per_image),
        hr_images=hr_images,
        pred_images=pred_images,
    )
