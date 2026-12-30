"""Fine-tune the conditional U-Net of LDM-SR on Dataset A (frozen VQ-VAE autoencoder).

Supports LoRA adapters (low VRAM / Colab T4) and full U-Net fine-tuning.

Example:
    python scripts/train_finetune.py --epochs 5 --lr 1e-4
    python scripts/train_finetune.py --mode full --epochs 3 --lr 2e-5
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.amp import GradScaler, autocast

from src.dataset import dataloader_from_config
from src.evaluator import evaluate_model
from src.model import LDMSRModel
from src.utils import get_logger, load_config, resolve_path, set_seed

LOGGER = get_logger("train_finetune")

TRAIN_LOG_COLUMNS = ["epoch", "train_loss", "val_psnr", "val_ssim", "val_lpips", "val_steps", "val_time_s"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune LDM-SR U-Net (autoencoder frozen).")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--mode", choices=["lora", "full"], default=None, help="Override fine_tune_mode")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint to resume/initialize from")
    parser.add_argument("--output-dir", type=str, default=None, help="Checkpoint root directory")
    parser.add_argument("--steps", type=int, default=None, help="DDIM steps used for validation samples")
    parser.add_argument("--val-samples", type=int, default=None, help="Number of validation images to restore")
    parser.add_argument("--no-val", action="store_true", help="Skip validation and checkpoint selection")
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def append_log_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=TRAIN_LOG_COLUMNS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    train_cfg = cfg["train"]
    if args.mode:
        train_cfg["fine_tune_mode"] = args.mode
    if args.epochs is not None:
        train_cfg["epochs"] = args.epochs
    if args.lr is not None:
        train_cfg["learning_rate"] = args.lr

    seed = args.seed if args.seed is not None else int(cfg["project"].get("seed", 42))
    set_seed(seed)
    out_root = resolve_path(args.output_dir) or (resolve_path(cfg["project"]["output_dir"]) / "checkpoints")
    samples_dir = resolve_path(cfg["project"]["output_dir"]) / "samples"
    log_path = resolve_path(cfg["project"]["output_dir"]) / "train_log.csv"
    assert out_root is not None
    out_root.mkdir(parents=True, exist_ok=True)

    model = LDMSRModel.from_config(cfg, training=True)
    if args.resume:
        LOGGER.info("Loading initial checkpoint: %s", args.resume)
        model.load_finetune_checkpoint(args.resume, merge=False)

    trainable = model.prepare_for_training(cfg)
    tr_cnt, tot_cnt = model.trainable_parameter_count()
    LOGGER.info(
        "Fine-tune mode=%s | trainable=%d / %d U-Net params (%.2f%%) | VQ-VAE frozen | device=%s",
        train_cfg["fine_tune_mode"],
        tr_cnt,
        tot_cnt,
        100.0 * tr_cnt / max(1, tot_cnt),
        model.device,
    )
    if not trainable:
        raise RuntimeError("No trainable parameters found; check LoRA target modules or fine_tune_mode.")

    optimizer = torch.optim.AdamW(trainable, lr=float(train_cfg["learning_rate"]), weight_decay=float(train_cfg.get("weight_decay", 0.0)))
    use_amp = model.device.type == "cuda" and str(train_cfg.get("amp", "auto")) != "off"
    scaler = GradScaler("cuda", enabled=use_amp)
    amp_dtype = torch.bfloat16 if str(cfg["project"].get("precision", "auto")) == "bf16" else torch.float16

    train_loader = dataloader_from_config(
        cfg,
        split="train",
        dataset_name="a",
        batch_size=int(train_cfg.get("batch_size", 1)),
        shuffle=True,
        augment=True,
        num_workers=int(train_cfg.get("num_workers", 0)),
        max_samples=train_cfg.get("max_train_samples"),
    )
    val_loader = None
    if not args.no_val:
        val_loader = dataloader_from_config(
            cfg,
            split="val",
            dataset_name="a",
            batch_size=1,
            shuffle=False,
            augment=False,
            num_workers=int(train_cfg.get("num_workers", 0)),
        )

    val_steps = args.steps or int(cfg.get("model", {}).get("default_ddim_steps", 50))
    select_metric = str(train_cfg.get("select_metric", "psnr")).lower()
    best_score = float("-inf") if select_metric == "psnr" else float("inf")
    epochs = int(train_cfg["epochs"])
    accum = max(1, int(train_cfg.get("gradient_accumulation_steps", 1)))
    log_every = max(1, int(train_cfg.get("log_every", 10)))

    for epoch in range(1, epochs + 1):
        model.pipe.unet.train()
        model.pipe.vqvae.eval()
        optimizer.zero_grad(set_to_none=True)
        epoch_start = time.perf_counter()
        running_loss = 0.0
        n_steps = 0

        for step, batch in enumerate(train_loader, start=1):
            lr = batch["lr"].to(model.device, dtype=model.dtype)
            hr = batch["hr"].to(model.device, dtype=model.dtype)
            with autocast(device_type=model.device.type, dtype=amp_dtype, enabled=use_amp):
                loss = model.compute_ldm_loss(lr, hr) / accum
            scaler.scale(loss).backward()
            running_loss += float(loss.detach()) * accum
            n_steps += 1
            if step % accum == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            if step % log_every == 0:
                LOGGER.info("epoch %d | step %d/%d | loss=%.5f", epoch, step, len(train_loader), running_loss / n_steps)

        if n_steps % accum != 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        avg_loss = running_loss / max(1, n_steps)
        epoch_time = time.perf_counter() - epoch_start
        row: dict[str, Any] = {"epoch": epoch, "train_loss": round(avg_loss, 6), "val_psnr": "", "val_ssim": "", "val_lpips": "", "val_steps": "", "val_time_s": ""}
        LOGGER.info("Epoch %d/%d complete | L_LDM=%.5f | %.1fs", epoch, epochs, avg_loss, epoch_time)

        val_summary = None
        if val_loader is not None and (epoch % max(1, int(train_cfg.get("val_interval", 1))) == 0 or epoch == epochs):
            was_training = model.pipe.unet.training
            model.pipe.unet.eval()
            result = evaluate_model(
                model=model,
                loader=val_loader,
                steps=val_steps,
                dataset_label="Dataset A (val)",
                model_label=f"Fine-tuned ep{epoch:03d}",
                eta=float(cfg.get("model", {}).get("eta", 0.0)),
                num_samples=args.val_samples if args.val_samples is not None else int(train_cfg.get("val_samples", 2)),
                compute_lpips=True,
                save_grid_path=samples_dir / f"finetune_epoch{epoch:03d}_steps{val_steps}.png",
                seed=seed,
                use_amp=model.device.type == "cuda",
            )
            if was_training:
                model.pipe.unet.train()
            val_summary = result.to_csv_row()
            row.update(
                {
                    "val_psnr": round(result.psnr, 4),
                    "val_ssim": round(result.ssim, 5),
                    "val_lpips": round(result.lpips, 5) if result.lpips is not None else "",
                    "val_steps": val_steps,
                    "val_time_s": round(result.avg_inference_time, 3),
                }
            )
            LOGGER.info(
                "Validation | PSNR=%.2f dB | SSIM=%.4f | LPIPS=%.4f | %.2fs/image",
                result.psnr,
                result.ssim,
                result.lpips if result.lpips is not None else float("nan"),
                result.avg_inference_time,
            )

        append_log_row(log_path, row)

        if epoch % max(1, int(train_cfg.get("checkpoint_interval", 1))) == 0 or epoch == epochs:
            meta = {"epoch": epoch, "train_loss": avg_loss, "val_metrics": val_summary, "seed": seed}
            model.save_checkpoint(out_root / f"epoch{epoch:03d}", extra=meta)
            model.save_checkpoint(out_root / "last", extra=meta)
            if val_summary is not None:
                score = float(val_summary["PSNR"] if select_metric == "psnr" else val_summary["LPIPS"])
                improved = score > best_score if select_metric == "psnr" else score < best_score
                if improved:
                    best_score = score
                    model.save_checkpoint(out_root / "best", extra={**meta, "best_metric": select_metric, "best_score": score})
                    LOGGER.info("New best checkpoint (%s=%.4f) -> %s", select_metric, score, out_root / "best")

    LOGGER.info("Fine-tuning complete. Checkpoints: %s | Log: %s", out_root, log_path)


if __name__ == "__main__":
    main()
