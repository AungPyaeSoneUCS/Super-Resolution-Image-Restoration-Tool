"""PyTorch Dataset and DataLoader helpers for paired LR / HR super-resolution data."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.utils import find_image_pairs, resolve_path


class LRHRDataset(Dataset[dict[str, Any]]):
    """Paired low-resolution / high-resolution image dataset.

    Images are converted to RGB tensors in ``[-1, 1]`` (the value range expected by
    ``LDMSuperResolutionPipeline``), with shape ``(3, H, W)``.
    """

    def __init__(
        self,
        lr_dir: str | Path,
        hr_dir: str | Path,
        augment: bool = False,
        max_samples: int | None = None,
        scale_factor: int = 4,
    ) -> None:
        self.pairs = find_image_pairs(lr_dir, hr_dir)
        if max_samples is not None and max_samples > 0:
            self.pairs = self.pairs[:max_samples]
        if not self.pairs:
            raise FileNotFoundError(
                f"No matching LR/HR image pairs found in {lr_dir} and {hr_dir}. "
                "Run `python scripts/prepare_data.py` first."
            )
        self.augment = augment
        self.scale_factor = scale_factor

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        lr_path, hr_path = self.pairs[idx]
        with Image.open(lr_path) as im:
            lr = im.convert("RGB")
        with Image.open(hr_path) as im:
            hr = im.convert("RGB")

        # Consistent geometric augmentation on both LR and HR.
        if self.augment:
            if torch.rand(()) < 0.5:
                lr = lr.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                hr = hr.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if torch.rand(()) < 0.5:
                lr = lr.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                hr = hr.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            if lr.width == lr.height and torch.rand(()) < 0.25:
                k = int(torch.randint(1, 4, (1,)).item())
                lr = lr.rotate(90 * k)
                hr = hr.rotate(90 * k)

        expected_lr = (max(1, hr.width // self.scale_factor), max(1, hr.height // self.scale_factor))
        if lr.size != expected_lr:
            lr = lr.resize(expected_lr, Image.Resampling.BICUBIC)

        def _to_tensor(img: Image.Image) -> torch.Tensor:
            import numpy as np

            arr = np.asarray(img, dtype=np.float32) / 255.0
            return torch.from_numpy(arr).permute(2, 0, 1) * 2.0 - 1.0

        return {
            "lr": _to_tensor(lr),
            "hr": _to_tensor(hr),
            "lr_path": str(lr_path),
            "hr_path": str(hr_path),
            "name": lr_path.stem,
        }


def create_dataloader(
    lr_dir: str | Path,
    hr_dir: str | Path,
    batch_size: int = 1,
    shuffle: bool = False,
    augment: bool = False,
    num_workers: int = 0,
    max_samples: int | None = None,
    scale_factor: int = 4,
) -> DataLoader:
    """Build a DataLoader for an LR/HR folder pair."""
    dataset = LRHRDataset(
        lr_dir=lr_dir,
        hr_dir=hr_dir,
        augment=augment,
        max_samples=max_samples,
        scale_factor=scale_factor,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available() and num_workers > 0,
        drop_last=False,
    )


def dataloader_from_config(
    cfg: dict[str, Any],
    split: str,
    dataset_name: str = "a",
    **overrides: Any,
) -> DataLoader:
    """Create a DataLoader for ``train``/``val`` (Dataset A) or ``test`` (Dataset B)."""
    data_cfg = cfg["data"]
    ds_cfg = data_cfg[f"dataset_{dataset_name.lower()}"]
    scale = int(ds_cfg.get("lr_scale", 4))
    if split in {"train", "val"}:
        lr_dir = resolve_path(ds_cfg[f"{split}_lr"])
        hr_dir = resolve_path(ds_cfg[f"{split}_hr"])
    elif split == "test":
        lr_dir = resolve_path(ds_cfg["test_lr"])
        hr_dir = resolve_path(ds_cfg["test_hr"])
    else:
        raise ValueError(f"Unknown split: {split}")

    kwargs: dict[str, Any] = {
        "batch_size": int(overrides.pop("batch_size", 1)),
        "shuffle": split == "train" and overrides.pop("shuffle", True),
        "augment": split == "train" and overrides.pop("augment", True),
        "num_workers": int(overrides.pop("num_workers", cfg.get("train", {}).get("num_workers", 0))),
        "max_samples": overrides.pop("max_samples", None),
        "scale_factor": scale,
    }
    kwargs.update(overrides)
    return create_dataloader(lr_dir, hr_dir, **kwargs)
