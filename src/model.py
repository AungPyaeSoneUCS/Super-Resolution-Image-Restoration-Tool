"""Pretrained LDM-SR model wrapper (frozen f=4 VQ-VAE + conditional denoising U-Net).

Reference:
    Rombach et al., "High-Resolution Image Synthesis with Latent Diffusion Models",
    CVPR 2022. https://arxiv.org/abs/2112.10752

The first-stage autoencoder ``vqvae`` (E, D) with downsampling factor f=4 is always
frozen. Only the U-Net epsilon_theta is fine-tuned, using noise-prediction MSE in the
latent space, where the low-resolution conditioning image is concatenated along the
channel dimension with the noisy HR latent.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler, LDMSuperResolutionPipeline, UNet2DModel
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image

from src.utils import get_device, pil_to_tensor, resolve_dtype, resolve_path


class LDMSRModel:
    """Wrapper around ``LDMSuperResolutionPipeline`` for both inference and fine-tuning."""

    def __init__(
        self,
        pipe: LDMSuperResolutionPipeline,
        device: torch.device,
        dtype: torch.dtype,
        scale_factor: int = 4,
    ) -> None:
        self.pipe = pipe
        self.device = device
        self.dtype = dtype
        self.scale_factor = scale_factor
        # Separate scheduler for training so inference timesteps are never mutated.
        self.train_scheduler: DDIMScheduler = copy.deepcopy(pipe.scheduler)
        self.train_scheduler.alphas_cumprod = self.train_scheduler.alphas_cumprod.to(device)
        self.lora_enabled = False

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #
    @classmethod
    def from_config(cls, cfg: dict[str, Any], training: bool = False) -> "LDMSRModel":
        """Load the pretrained LDM-SR pipeline according to ``config.yaml``."""
        proj = cfg.get("project", {})
        device = get_device(proj.get("device", "auto"))
        # During fine-tuning we keep fp32 master weights and use AMP autocast on CUDA.
        dtype = torch.float32 if training else resolve_dtype(device, proj.get("precision", "auto"))
        cache_dir = resolve_path(proj.get("hf_cache_dir"))

        kwargs: dict[str, Any] = {"torch_dtype": dtype}
        variant = cfg.get("model", {}).get("variant")
        if variant:
            kwargs["variant"] = str(variant)
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            kwargs["cache_dir"] = str(cache_dir)

        pipe = LDMSuperResolutionPipeline.from_pretrained(proj.get("model_id"), **kwargs)
        pipe = pipe.to(device)
        pipe.set_progress_bar_config(disable=True)

        # The first-stage model (E, D) is ALWAYS frozen.
        pipe.vqvae.eval()
        pipe.vqvae.requires_grad_(False)
        pipe.unet.eval()

        cls._configure_attention(pipe, cfg, device)
        return cls(pipe=pipe, device=device, dtype=dtype, scale_factor=int(cfg.get("model", {}).get("scale_factor", 4)))

    @staticmethod
    def _configure_attention(pipe: LDMSuperResolutionPipeline, cfg: dict[str, Any], device: torch.device) -> None:
        """Enable memory-efficient attention / slicing where supported."""
        proj = cfg.get("project", {})
        use_xformers = bool(proj.get("enable_xformers", False))
        if use_xformers and device.type == "cuda":
            try:
                pipe.enable_xformers_memory_efficient_attention()
                return
            except (ImportError, RuntimeError, ValueError):
                pass
        slicing = proj.get("attention_slicing", "auto")
        if slicing == "auto" or slicing is True:
            try:
                pipe.enable_attention_slicing()
            except (AttributeError, RuntimeError):
                pass
        if device.type == "cuda" and bool(cfg.get("train", {}).get("gradient_checkpointing", False)):
            try:
                pipe.unet.enable_gradient_checkpointing()
            except (AttributeError, RuntimeError):
                pass

    # ------------------------------------------------------------------ #
    # Frozen autoencoder / diffusion training objective
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def encode_hr(self, hr: torch.Tensor) -> torch.Tensor:
        """Encode HR images into quantized VQ-VAE latents (f=4) with frozen E."""
        hr = hr.to(device=self.device, dtype=self.dtype)
        enc = self.pipe.vqvae.encode(hr).latents
        quant, _, _ = self.pipe.vqvae.quantize(enc)
        return quant

    def compute_ldm_loss(self, lr: torch.Tensor, hr: torch.Tensor) -> torch.Tensor:
        """Compute L_LDM = E_{z=E(hr), eps, t} || eps - eps_theta(z_t, c=lr, t) ||^2.

        Args:
            lr: (B, 3, H, W) low-res conditioning image in [-1, 1].
            hr: (B, 3, f*H, f*W) high-res target image in [-1, 1].
        """
        lr = lr.to(device=self.device, dtype=self.dtype)
        hr = hr.to(device=self.device, dtype=self.dtype)
        with torch.no_grad():
            z = self.encode_hr(hr)
        bsz = z.shape[0]
        timesteps = torch.randint(
            0,
            int(self.train_scheduler.config.num_train_timesteps),
            (bsz,),
            device=self.device,
            dtype=torch.long,
        )
        noise = torch.randn_like(z)
        noisy_latents = self.train_scheduler.add_noise(z, noise, timesteps)
        # Low-resolution conditioning via channel concatenation (6 input channels).
        unet_input = torch.cat([noisy_latents, lr], dim=1)
        noise_pred = self.pipe.unet(unet_input, timesteps).sample
        return F.mse_loss(noise_pred.float(), noise.float())

    # ------------------------------------------------------------------ #
    # Inference / restoration
    # ------------------------------------------------------------------ #
    @staticmethod
    def _pad_to_multiple(x: torch.Tensor, multiple: int = 32) -> tuple[torch.Tensor, tuple[int, int]]:
        """Pad (N,C,H,W) tensor on bottom/right so H and W are divisible by ``multiple``.

        Returns the padded tensor and the original (H, W) for later cropping.
        """
        _, _, h, w = x.shape
        pad_h = (multiple - h % multiple) % multiple
        pad_w = (multiple - w % multiple) % multiple
        if pad_h == 0 and pad_w == 0:
            return x, (h, w)
        # Pad: (left, right, top, bottom). Reflect requires pad < dim size.
        mode = "reflect"
        if h <= pad_h or w <= pad_w:
            mode = "replicate"
        x = torch.nn.functional.pad(x, (0, pad_w, 0, pad_h), mode=mode)
        return x, (h, w)

    @torch.no_grad()
    def restore(
        self,
        image: Image.Image | torch.Tensor,
        num_inference_steps: int = 50,
        eta: float = 0.0,
        generator: torch.Generator | None = None,
        output_type: str = "pil",
    ) -> Any:
        """Run DDIM sampling conditioned on ``image`` (LR), returning 4x HR output.

        Inputs with spatial sizes not divisible by 32 are reflect-padded before
        inference and cropped back to the original 4x size after decoding.
        """
        if isinstance(image, Image.Image):
            image = pil_to_tensor(image, device=self.device, dtype=self.dtype)
        elif isinstance(image, torch.Tensor):
            image = image.to(device=self.device, dtype=self.dtype)
            if image.ndim == 3:
                image = image.unsqueeze(0)
        else:
            raise TypeError("image must be a PIL.Image or torch.Tensor")

        image, (orig_h, orig_w) = self._pad_to_multiple(image, multiple=32)

        out = self.pipe(
            image=image,
            num_inference_steps=int(num_inference_steps),
            eta=float(eta),
            generator=generator,
            output_type=output_type,
            return_dict=True,
        ).images

        target_h, target_w = orig_h * 4, orig_w * 4
        if output_type == "pil":
            return [img.crop((0, 0, target_w, target_h)) if img.size != (target_w, target_h) else img for img in out]
        if isinstance(out, torch.Tensor) and out.shape[-2:] != (target_h, target_w):
            return out[..., :target_h, :target_w]
        # numpy output: (B, H, W, C)
        try:
            import numpy as _np
            if isinstance(out, _np.ndarray) and out.shape[-3:-1] != (target_h, target_w):
                return out[..., :target_h, :target_w, :]
        except Exception:
            pass
        return out

    # ------------------------------------------------------------------ #
    # LoRA / checkpoint handling
    # ------------------------------------------------------------------ #
    def apply_lora(self, train_cfg: dict[str, Any]) -> None:
        """Wrap the trainable U-Net with LoRA adapters (PEFT)."""
        if self.lora_enabled:
            return
        lora_cfg = LoraConfig(
            r=int(train_cfg.get("lora_r", 4)),
            lora_alpha=int(train_cfg.get("lora_alpha", 4)),
            lora_dropout=float(train_cfg.get("lora_dropout", 0.05)),
            target_modules=list(train_cfg.get("lora_target_modules", ["to_q", "to_k", "to_v", "to_out.0"])),
            bias="none",
        )
        self.pipe.unet = get_peft_model(self.pipe.unet, lora_cfg)
        self.lora_enabled = True

    def prepare_for_training(self, cfg: dict[str, Any]) -> tuple[torch.nn.Parameter, ...]:
        """Freeze VQ-VAE, select LoRA or full U-Net fine-tuning, return trainable params."""
        mode = str(cfg.get("train", {}).get("fine_tune_mode", "lora")).lower()
        self.pipe.vqvae.eval()
        self.pipe.vqvae.requires_grad_(False)
        if mode == "lora":
            self.apply_lora(cfg["train"])
            self.pipe.unet.train()
            # Keep base U-Net weights frozen; only adapters are trainable.
            for name, param in self.pipe.unet.named_parameters():
                param.requires_grad = "lora_" in name
        elif mode == "full":
            self.pipe.unet.requires_grad_(True)
            self.pipe.unet.train()
        else:
            raise ValueError(f"Unknown fine_tune_mode: {mode}")
        return tuple(p for p in self.pipe.unet.parameters() if p.requires_grad)

    @property
    def is_peft(self) -> bool:
        return isinstance(self.pipe.unet, PeftModel)

    def trainable_parameter_count(self) -> tuple[int, int]:
        total = sum(p.numel() for p in self.pipe.unet.parameters())
        trainable = sum(p.numel() for p in self.pipe.unet.parameters() if p.requires_grad)
        return trainable, total

    def save_checkpoint(self, path: str | Path, extra: dict[str, Any] | None = None) -> Path:
        """Save LoRA adapter or full U-Net weights plus a metadata JSON."""
        out = resolve_path(path)
        assert out is not None
        out.mkdir(parents=True, exist_ok=True)
        if self.is_peft:
            self.pipe.unet.save_pretrained(out)
            mode = "lora"
        else:
            self.pipe.unet.save_pretrained(out / "unet")
            mode = "full"
        meta = {"fine_tune_mode": mode, "base_model_id": self.pipe.config.get("_name_or_path")}
        if extra:
            meta.update(extra)
        with open(out / "checkpoint_meta.json", "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)
        return out

    def load_finetune_checkpoint(self, path: str | Path, merge: bool = True) -> None:
        """Load a LoRA adapter or full U-Net checkpoint into this model."""
        from safetensors.torch import load_file

        ckpt = resolve_path(path)
        if ckpt is None or not ckpt.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        if (ckpt / "adapter_config.json").exists():
            self.pipe.unet = PeftModel.from_pretrained(self.pipe.unet, str(ckpt))
            self.lora_enabled = True
            if merge:
                self.pipe.unet = self.pipe.unet.merge_and_unload()
                self.lora_enabled = False
            self.pipe.unet = self.pipe.unet.to(device=self.device, dtype=self.dtype)
        elif (ckpt / "unet" / "config.json").exists():
            self.pipe.unet = UNet2DModel.from_pretrained(ckpt / "unet", torch_dtype=self.dtype).to(self.device)
        elif ckpt.is_file() and ckpt.suffix == ".safetensors":
            self.pipe.unet.load_state_dict(load_file(str(ckpt), device="cpu"), strict=True)
            self.pipe.unet = self.pipe.unet.to(device=self.device, dtype=self.dtype)
        elif ckpt.is_file() and ckpt.suffix in {".pt", ".pth", ".bin"}:
            state = torch.load(str(ckpt), map_location="cpu", weights_only=True)
            self.pipe.unet.load_state_dict(state, strict=True)
            self.pipe.unet = self.pipe.unet.to(device=self.device, dtype=self.dtype)
        else:
            raise ValueError(f"Unrecognized checkpoint layout: {ckpt}")
        self.pipe.unet.eval()
