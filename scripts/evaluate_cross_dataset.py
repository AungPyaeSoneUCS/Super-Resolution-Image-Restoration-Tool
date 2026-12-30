"""Cross-dataset benchmark: Pretrained Baseline vs. Fine-Tuned on Dataset B.

Writes ``outputs/metrics_report.csv`` with columns:
    Dataset | Model | Sampling Steps | PSNR | SSIM | LPIPS | Avg Inference Time (s)

Example:
    python scripts/evaluate_cross_dataset.py
    python scripts/evaluate_cross_dataset.py --checkpoint outputs/checkpoints/best --steps 20 50
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.dataset import dataloader_from_config
from src.evaluator import evaluate_model
from src.metrics import FIDCalculator
from src.model import LDMSRModel
from src.utils import get_logger, list_checkpoints, load_config, resolve_path, set_seed, write_metrics_rows

LOGGER = get_logger("evaluate_cross_dataset")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark Baseline vs. Fine-tuned on Dataset B.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None, help="Fine-tuned checkpoint (defaults to best)")
    parser.add_argument("--steps", type=int, nargs="+", default=None)
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--no-baseline", action="store_true")
    parser.add_argument("--no-finetuned", action="store_true")
    parser.add_argument("--no-lpips", action="store_true")
    parser.add_argument("--compute-fid", action="store_true")
    parser.add_argument("--output-csv", type=str, default=None)
    parser.add_argument("--samples-dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    seed = args.seed if args.seed is not None else int(cfg["project"].get("seed", 42))
    set_seed(seed)

    eval_cfg = cfg.get("eval", {})
    steps_list = args.steps or [int(s) for s in eval_cfg.get("steps", [20, 50, 100])]
    batch_size = args.batch_size or int(eval_cfg.get("batch_size", 1))
    compute_lpips = not args.no_lpips and bool(eval_cfg.get("compute_lpips", True))
    compute_fid = args.compute_fid or bool(eval_cfg.get("compute_fid", False))
    out_root = resolve_path(cfg["project"]["output_dir"])
    assert out_root is not None
    output_csv = resolve_path(args.output_csv or eval_cfg.get("output_csv", "outputs/metrics_report.csv"))
    samples_dir = resolve_path(args.samples_dir) or (out_root / "samples")

    checkpoint = resolve_path(args.checkpoint)
    if checkpoint is None and (out_root / "checkpoints" / "best").exists():
        checkpoint = out_root / "checkpoints" / "best"
    if checkpoint is None and not args.no_finetuned:
        available = list_checkpoints(out_root / "checkpoints")
        checkpoint = available[-1] if available else None
    if checkpoint is None and not args.no_finetuned:
        LOGGER.warning("No fine-tuned checkpoint found; skipping fine-tuned evaluation. Run train_finetune.py first.")
        args.no_finetuned = True

    loader = dataloader_from_config(
        cfg,
        split="test",
        dataset_name="b",
        batch_size=batch_size,
        shuffle=False,
        augment=False,
        max_samples=args.num_samples,
    )
    LOGGER.info("Dataset B test set: %d LR/HR pairs", len(loader.dataset))

    variants: list[tuple[str, Path | None]] = []
    if not args.no_baseline:
        variants.append(("Pretrained Baseline", None))
    if not args.no_finetuned:
        variants.append(("Fine-Tuned", checkpoint))

    rows = []
    fid_path = out_root / "metrics" / "fid_scores.json"
    fid_data: dict[str, float] = {}
    if fid_path.exists():
        try:
            fid_data = json.loads(fid_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            fid_data = {}

    for model_label, ckpt in variants:
        model = LDMSRModel.from_config(cfg)
        if ckpt is not None:
            LOGGER.info("Loading fine-tuned checkpoint: %s", ckpt)
            model.load_finetune_checkpoint(ckpt, merge=True)

        for steps in steps_list:
            tag = "baseline" if ckpt is None else "finetuned"
            grid_path = samples_dir / f"dataset_b_{tag}_steps{steps}.png"
            result = evaluate_model(
                model=model,
                loader=loader,
                steps=steps,
                dataset_label="Dataset B (test)",
                model_label=model_label,
                eta=float(cfg.get("model", {}).get("eta", 0.0)),
                num_samples=args.num_samples,
                compute_lpips=compute_lpips,
                save_grid_path=grid_path if eval_cfg.get("save_samples", True) else None,
                seed=seed,
                use_amp=model.device.type == "cuda",
            )
            rows.append(result.to_csv_row())
            LOGGER.info(
                "%s | steps=%d | PSNR=%.2f dB | SSIM=%.4f | LPIPS=%.4f | time=%.2fs",
                model_label,
                steps,
                result.psnr,
                result.ssim,
                result.lpips if result.lpips is not None else float("nan"),
                result.avg_inference_time,
            )
            if compute_fid and len(result.hr_images) >= int(eval_cfg.get("fid_min_samples", 20)):
                fid = FIDCalculator(
                    device=model.device,
                    extractor=str(eval_cfg.get("fid_feature_extractor", "resnet18")),
                    batch_size=int(eval_cfg.get("fid_batch_size", 8)),
                )(result.hr_images, result.pred_images)
                fid_data[f"Dataset B (test)|{model_label}|steps{steps}"] = round(fid, 4)
                LOGGER.info("FID (%s, steps=%d): %.3f", model_label, steps, fid)

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    assert output_csv is not None
    write_metrics_rows(rows, output_csv)
    if compute_fid:
        fid_path.parent.mkdir(parents=True, exist_ok=True)
        fid_path.write_text(json.dumps(fid_data, indent=2), encoding="utf-8")
    LOGGER.info("Cross-dataset report saved to %s", output_csv)

    try:
        import pandas as pd

        print("\n=== Dataset B: Baseline vs. Fine-Tuned ===")
        print(pd.read_csv(output_csv).tail(len(rows)).to_string(index=False))
    except Exception:
        pass


if __name__ == "__main__":
    main()
