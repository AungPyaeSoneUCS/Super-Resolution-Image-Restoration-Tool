"""Image quality metrics for super-resolution: PSNR, SSIM, LPIPS, and optional FID."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from src.utils import to_pil


def _as_uint8_array(image: Image.Image | np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"), dtype=np.uint8)
    pil = to_pil(image)
    return np.asarray(pil, dtype=np.uint8)


def compute_psnr(hr: Image.Image | np.ndarray | torch.Tensor, pred: Image.Image | np.ndarray | torch.Tensor) -> float:
    """Peak Signal-to-Noise Ratio (dB), higher is better."""
    a = _as_uint8_array(hr)
    b = _as_uint8_array(pred)
    if a.shape != b.shape:
        b = np.asarray(to_pil(b).resize((a.shape[1], a.shape[0]), Image.Resampling.BICUBIC), dtype=np.uint8)
    return float(peak_signal_noise_ratio(a, b, data_range=255))


def compute_ssim(hr: Image.Image | np.ndarray | torch.Tensor, pred: Image.Image | np.ndarray | torch.Tensor) -> float:
    """Structural Similarity Index (0-1), higher is better."""
    a = _as_uint8_array(hr)
    b = _as_uint8_array(pred)
    if a.shape != b.shape:
        b = np.asarray(to_pil(b).resize((a.shape[1], a.shape[0]), Image.Resampling.BICUBIC), dtype=np.uint8)
    win_size = min(7, a.shape[0] - (a.shape[0] % 2) - 1, a.shape[1] - (a.shape[1] % 2) - 1)
    win_size = max(3, win_size)
    return float(
        structural_similarity(
            a,
            b,
            data_range=255,
            channel_axis=-1 if a.ndim == 3 else None,
            win_size=win_size,
            use_sample_covariance=False if win_size < 7 else True,
        )
    )


class LPIPSMetric:
    """Lazy loader for the AlexNet-based LPIPS perceptual distance (lower is better)."""

    def __init__(self, device: torch.device | str = "cpu", net: str = "alex") -> None:
        import lpips

        self.device = torch.device(device)
        self.model = lpips.LPIPS(net=net).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def __call__(
        self,
        hr: Image.Image | np.ndarray | torch.Tensor,
        pred: Image.Image | np.ndarray | torch.Tensor,
    ) -> float:
        hr_pil, pred_pil = to_pil(hr), to_pil(pred)
        # LPIPS' AlexNet backbone requires matching sizes (>= 32 px per side).
        target = (max(64, hr_pil.width), max(64, hr_pil.height))
        if hr_pil.size != target:
            hr_pil = hr_pil.resize(target, Image.Resampling.LANCZOS)
        if pred_pil.size != target:
            pred_pil = pred_pil.resize(target, Image.Resampling.LANCZOS)

        def _tensor(x: Image.Image) -> torch.Tensor:
            arr = np.asarray(x, dtype=np.float32) / 255.0
            t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
            return t.to(self.device)

        return float(self.model(_tensor(hr_pil), _tensor(pred_pil), normalize=False).item())


_LPIPS_CACHE: dict[tuple[str, str], LPIPSMetric] = {}


def compute_lpips(
    hr: Image.Image | np.ndarray | torch.Tensor,
    pred: Image.Image | np.ndarray | torch.Tensor,
    device: torch.device | str = "cpu",
    net: str = "alex",
) -> float:
    """Compute LPIPS using a cached model instance."""
    key = (str(device), net)
    if key not in _LPIPS_CACHE:
        _LPIPS_CACHE[key] = LPIPSMetric(device=device, net=net)
    return _LPIPS_CACHE[key](hr, pred)


def compute_pair_metrics(
    hr: Image.Image | np.ndarray | torch.Tensor,
    pred: Image.Image | np.ndarray | torch.Tensor,
    with_lpips: bool = True,
    lpips_device: torch.device | str = "cpu",
) -> dict[str, float]:
    """Compute PSNR / SSIM / (optionally) LPIPS for one HR vs. prediction pair."""
    out = {"psnr": compute_psnr(hr, pred), "ssim": compute_ssim(hr, pred)}
    if with_lpips:
        out["lpips"] = compute_lpips(hr, pred, device=lpips_device)
    return out


class FIDCalculator:
    """Optional Frechet Inception Distance between two image sets (lower is better).

    Uses a frozen ImageNet-pretrained feature extractor (ResNet-18 by default, or
    Inception-v3 when ``extractor='inception'``) and the standard FID formula.
    """

    def __init__(
        self,
        device: torch.device | str = "cpu",
        extractor: str = "resnet18",
        batch_size: int = 8,
    ) -> None:
        import torchvision.models as models

        self.device = torch.device(device)
        self.batch_size = batch_size
        weights = models.ResNet18_Weights.DEFAULT if extractor == "resnet18" else models.Inception_V3_Weights.DEFAULT
        net = models.resnet18(weights=weights) if extractor == "resnet18" else models.inception_v3(weights=weights, aux_logits=False)
        if extractor == "resnet18":
            net.fc = torch.nn.Identity()
        else:
            net.fc = torch.nn.Identity()
            net.AuxLogits = None
        self.model = net.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def features(self, images: Sequence[Image.Image | np.ndarray | torch.Tensor]) -> np.ndarray:
        feats = []
        for i in range(0, len(images), self.batch_size):
            batch = []
            for img in images[i : i + self.batch_size]:
                arr = _as_uint8_array(img).astype(np.float32) / 255.0
                t = torch.from_numpy(arr).permute(2, 0, 1)
                batch.append(t)
            x = torch.stack(batch).to(self.device)
            x = torch.nn.functional.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
            mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
            x = (x - mean) / std
            feats.append(self.model(x).float().cpu().numpy())
        return np.concatenate(feats, axis=0)

    @staticmethod
    def _fid_from_features(f1: np.ndarray, f2: np.ndarray) -> float:
        from scipy.linalg import sqrtm

        mu1, mu2 = f1.mean(axis=0), f2.mean(axis=0)
        sigma1 = np.cov(f1, rowvar=False)
        sigma2 = np.cov(f2, rowvar=False)
        if sigma1.ndim == 0:
            sigma1 = sigma1.reshape(1, 1)
            sigma2 = sigma2.reshape(1, 1)
        diff = mu1 - mu2
        covmean = sqrtm(sigma1.dot(sigma2))
        if not np.isfinite(covmean).all():
            eps = 1e-6
            offset = np.eye(sigma1.shape[0]) * eps
            covmean = sqrtm((sigma1 + offset).dot(sigma2 + offset))
        covmean = np.real(covmean)
        fid = float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2.0 * np.trace(covmean))
        return max(0.0, fid)

    def __call__(
        self,
        real_images: Iterable[Image.Image | np.ndarray | torch.Tensor],
        fake_images: Iterable[Image.Image | np.ndarray | torch.Tensor],
    ) -> float:
        f1 = self.features(list(real_images))
        f2 = self.features(list(fake_images))
        return self._fid_from_features(f1, f2)


def summarize_metrics(values: Sequence[dict[str, float]]) -> dict[str, float]:
    """Average a list of per-image metric dicts."""
    if not values:
        return {}
    keys = set().union(*(v.keys() for v in values))
    return {k: float(np.mean([v[k] for v in values if k in v])) for k in sorted(keys)}
