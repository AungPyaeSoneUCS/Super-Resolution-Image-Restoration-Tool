"""Evaluate the pretrained LDM-SR baseline BEFORE any fine-tuning.

Example:
    python scripts/baseline_eval.py --steps 20 50 --num-samples 4
    python scripts/baseline_eval.py --dataset b --split test --steps 100
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import dataloader_from_config
from src.evaluator import evaluate_model
from src.metrics import FIDCalculator
from src.model import LDMSRModel
from src.utils import get_logger, load_config, resolve_path, set_seed, write_metrics_rows

LOGGER = get_logger("baseline_eval")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the pretrained LDM-SR baseline.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--dataset", choices=["a", "b"], default="a", help="Dataset A (val) or B (test)")
    parser.add_argument("--split", choices=["val", "test"], default=None, help="Override split name")
    parser.add_argument("--steps", type=int, nargs="+", default=None, help="DDIM sampling steps to evaluate")
    parser.add_argument("--num-samples", type=int, default=None, help="Limit number of images")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--eta", type=float, default=None)
    parser.add_argument("--output-csv", type=str, default=None)
    parser.add_argument("--samples-dir", type=str, default=None)
    parser.add_argument("--no-lpips", action="store_true")
    parser.add_argument("--compute-fid", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    seed = args.seed if args.seed is not None else int(cfg["project"].get("seed", 42))
    set_seed(seed)

    split = args.split or ("val" if args.dataset == "a" else "test")
    dataset_label = f"Dataset {args.dataset.upper()} ({split})"
    steps_list = args.steps or [int(s) for s in cfg.get("eval", {}).get("steps", [20, 50, 100])]
    eta = args.eta if args.eta is not None else float(cfg.get("model", {}).get("eta", 0.0))
    batch_size = args.batch_size or int(cfg.get("eval", {}).get("batch_size", 1))
    compute_lpips = not args.no_lpips and bool(cfg.get("eval", {}).get("compute_lpips", True))
    output_csv = resolve_path(args.output_csv or cfg.get("eval", {}).get("output_csv", "outputs/metrics_report.csv"))
    samples_dir = resolve_path(args.samples_dir) or (resolve_path(cfg["project"]["output_dir"]) / "samples")

    loader = dataloader_from_config(
        cfg,
        split=split,
        dataset_name=args.dataset,
        batch_size=batch_size,
        shuffle=False,
        augment=False,
        max_samples=args.num_samples,
    )
    LOGGER.info("Loaded %d pairs from %s", len(loader.dataset), dataset_label)

    model = LDMSRModel.from_config(cfg)
    LOGGER.info("Device=%s dtype=%s", model.device, model.dtype)
    rows = []
    for steps in steps_list:
        grid_path = samples_dir / f"baseline_dataset{args.dataset}_{split}_steps{steps}.png"
        result = evaluate_model(
            model=model,
            loader=loader,
            steps=steps,
            dataset_label=dataset_label,
            model_label="Pretrained Baseline",
            eta=eta,
            num_samples=args.num_samples,
            compute_lpips=compute_lpips,
            save_grid_path=grid_path if cfg.get("eval", {}).get("save_samples", True) else None,
            seed=seed,
            use_amp=model.device.type == "cuda",
        )
        row = result.to_csv_row()
        rows.append(row)
        LOGGER.info(
            "Baseline | %s | steps=%d | PSNR=%.2f dB | SSIM=%.4f | LPIPS=%.4f | time=%.2fs (%d imgs)",
            dataset_label,
            steps,
            result.psnr,
            result.ssim,
            result.lpips if result.lpips is not None else float("nan"),
            result.avg_inference_time,
            result.num_images,
        )

        if args.compute_fid and len(result.hr_images) >= int(cfg.get("eval", {}).get("fid_min_samples", 20)):
            fid = FIDCalculator(
                device=model.device,
                extractor=cfg.get("eval", {}).get("fid_feature_extractor", "resnet18"),
                batch_size=int(cfg.get("eval", {}).get("fid_batch_size", 8)),
            )(result.hr_images, result.pred_images)
            LOGGER.info("FID (steps=%d): %.3f", steps, fid)
            fid_path = resolve_path(cfg["project"]["output_dir"]) / "metrics" / "fid_scores.json"
            fid_path.parent.mkdir(parents=True, exist_ok=True)
            data = json.loads(fid_path.read_text(encoding="utf-8")) if fid_path.exists() else {}
            data[f"{dataset_label}|Pretrained Baseline|steps{steps}"] = round(fid, 4)
            fid_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    assert output_csv is not None
    write_metrics_rows(rows, output_csv)
    LOGGER.info("Saved metrics to %s", output_csv)


if __name__ == "__main__":
    main()
