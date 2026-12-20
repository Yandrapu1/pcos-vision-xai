"""Standalone evaluation and quantitative XAI faithfulness check for a saved checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pcos_xai.config import load_config, resolve_device, seed_everything
from pcos_xai.data.dataset import build_dataloaders
from pcos_xai.data.preprocessing import build_transforms
from pcos_xai.evaluation.metrics import evaluate_classifier
from pcos_xai.evaluation.plots import (
    plot_confusion_matrix,
    plot_roc_and_pr_curves,
    plot_xai_comparison_grid,
)
from pcos_xai.models.profiling import profile_model
from pcos_xai.training.trainer import load_checkpoint
from pcos_xai.xai.faithfulness import evaluate_dataset_faithfulness


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained PCOS MobileNetV2 checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--xai-samples", type=int, default=20)
    args = parser.parse_args()

    out_dir = args.output_dir or args.checkpoint.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(42)
    device = resolve_device("auto")

    model, ckpt = load_checkpoint(args.checkpoint, device=device)
    cfg = load_config(None)
    saved_cfg = ckpt.get("config", {})
    if "data" in saved_cfg:
        for k, v in saved_cfg["data"].items():
            if hasattr(cfg.data, k):
                setattr(cfg.data, k, v)
    cfg.data.data_dir = args.data_dir

    bundle = build_dataloaders(cfg)
    eval_loader = bundle.test_loader if len(bundle.test_records) > 0 else bundle.val_loader
    eval_records = bundle.test_records if len(bundle.test_records) > 0 else bundle.val_records

    eval_res = evaluate_classifier(model, eval_loader, device=device, threshold=args.threshold)
    (out_dir / "evaluation_summary.json").write_text(json.dumps(eval_res, indent=2), encoding="utf-8")

    profile = profile_model(model, image_size=cfg.data.image_size, device=device, warmup_runs=5, timed_runs=25)
    (out_dir / "model_profile.json").write_text(json.dumps(profile.to_dict(), indent=2), encoding="utf-8")

    faith_summary = {}
    for method in ("gradcam", "gradcam++", "layercam"):
        faith_summary[method] = evaluate_dataset_faithfulness(
            model=model,
            loader=eval_loader,
            target_layer=saved_cfg.get("xai", {}).get("target_layer", "features.18"),
            method=method,
            max_samples=min(args.xai_samples, len(eval_records)),
        )
    (out_dir / "faithfulness_summary.json").write_text(json.dumps(faith_summary, indent=2), encoding="utf-8")

    figures_dir = out_dir / "figures"
    plot_confusion_matrix(eval_res["metrics"]["confusion_matrix"], figures_dir / "confusion_matrix.png")
    plot_roc_and_pr_curves(eval_res["y_true"], eval_res["y_prob"], figures_dir / "roc_pr_curves.png")
    _, eval_tf = build_transforms(
        image_size=cfg.data.image_size,
        use_clahe=cfg.data.use_clahe,
        clahe_clip_limit=cfg.data.clahe_clip_limit,
        clahe_grid_size=cfg.data.clahe_grid_size,
    )
    plot_xai_comparison_grid(
        model=model,
        records=eval_records,
        eval_transform=eval_tf,
        out_path=figures_dir / "xai_comparison_grid.png",
        num_samples=min(6, len(eval_records)),
    )

    print("Evaluation metrics:", json.dumps(eval_res["metrics"], indent=2))
    print("Faithfulness summary:", json.dumps(faith_summary, indent=2))


if __name__ == "__main__":
    main()
