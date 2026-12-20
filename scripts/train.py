"""End-to-end training, evaluation, profiling, and XAI report pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pcos_xai.config import load_config, resolve_device, save_config, seed_everything
from pcos_xai.data.dataset import build_dataloaders
from pcos_xai.data.preprocessing import build_transforms
from pcos_xai.evaluation.metrics import evaluate_classifier
from pcos_xai.evaluation.plots import (
    plot_confusion_matrix,
    plot_roc_and_pr_curves,
    plot_training_curves,
    plot_xai_comparison_grid,
)
from pcos_xai.models.mobilenetv2 import build_model
from pcos_xai.models.profiling import profile_model
from pcos_xai.training.trainer import TwoPhaseTrainer
from pcos_xai.xai.faithfulness import evaluate_dataset_faithfulness


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MobileNetV2 for PCOS ultrasound detection with Grad-CAM XAI.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--data-dir", type=str, default=None, help="Override data.data_dir from config.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override training.output_dir.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--split-mode", type=str, choices=["dedup_stratified", "original_with_val"], default=None)
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet pretraining.")
    parser.add_argument("--no-clahe", action="store_true", help="Disable CLAHE preprocessing.")
    parser.add_argument("--skip-xai-eval", action="store_true", help="Skip XAI faithfulness quantitative pass.")
    parser.add_argument("--export-onnx", action="store_true", help="Export best checkpoint to ONNX after training.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config if args.config.exists() else None)

    if args.data_dir is not None:
        cfg.data.data_dir = args.data_dir
    if args.output_dir is not None:
        cfg.training.output_dir = args.output_dir
    if args.epochs is not None:
        cfg.training.epochs = args.epochs
    if args.batch_size is not None:
        cfg.data.batch_size = args.batch_size
    if args.split_mode is not None:
        cfg.data.split_mode = args.split_mode
    if args.no_pretrained:
        cfg.model.pretrained = False
    if args.no_clahe:
        cfg.data.use_clahe = False

    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)
    out_dir = Path(cfg.training.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out_dir / "resolved_config.yaml")

    print(f"Using device: {device}")
    print(f"Auditing and loading dataset from: {cfg.data.data_dir}")
    bundle = build_dataloaders(cfg)
    bundle.audit_report.save(out_dir / "audit_report.json")
    print(
        f"Dataset ready -> train={len(bundle.train_records)}, "
        f"val={len(bundle.val_records)}, test={len(bundle.test_records)} "
        f"(corrupted={len(bundle.audit_report.corrupted_files)}, "
        f"exact_dups_removed={bundle.audit_report.exact_duplicates_removed}, "
        f"perceptual_dups_removed={bundle.audit_report.perceptual_duplicates_removed}, "
        f"cross_split_leakage_caught={bundle.audit_report.cross_split_leakage_caught})"
    )

    model = build_model(
        backbone=cfg.model.backbone,
        num_classes=cfg.model.num_classes,
        pretrained=cfg.model.pretrained,
        width_mult=cfg.model.width_mult,
        dropout=cfg.model.dropout,
    ).to(device)

    profile = profile_model(model, image_size=cfg.data.image_size, device=device, warmup_runs=5, timed_runs=25)
    (out_dir / "model_profile.json").write_text(json.dumps(profile.to_dict(), indent=2), encoding="utf-8")
    print(
        f"Model Profile ({profile.backbone}): {profile.total_params:,} params | "
        f"{profile.serialized_size_mb:.2f} MB | {profile.gflops:.4f} GFLOPs | "
        f"{profile.latency_mean_ms:.2f} ms/img on {profile.device}"
    )

    trainer = TwoPhaseTrainer(model=model, cfg=cfg, device=device, class_weights=bundle.class_weights)
    history = trainer.fit(
        train_loader=bundle.train_loader,
        val_loader=bundle.val_loader,
        output_dir=out_dir,
        extra_metadata={
            "model_profile": profile.to_dict(),
            "audit_summary": bundle.audit_report.to_dict(),
        },
    )

    eval_loader = bundle.test_loader if len(bundle.test_records) > 0 else bundle.val_loader
    eval_records = bundle.test_records if len(bundle.test_records) > 0 else bundle.val_records
    eval_res = evaluate_classifier(model, eval_loader, device=device, threshold=0.5)
    (out_dir / "evaluation_summary.json").write_text(json.dumps(eval_res, indent=2), encoding="utf-8")

    m = eval_res["metrics"]
    print("\n=== Held-Out Test Evaluation (@ threshold=0.50) ===")
    print(
        f"Accuracy={m['accuracy']:.4f} | Sensitivity={m['sensitivity_recall']:.4f} | "
        f"Specificity={m['specificity']:.4f} | F1={m['f1_score']:.4f} | "
        f"ROC-AUC={m['roc_auc']:.4f} | PR-AUC={m['pr_auc']:.4f} | ECE={m['ece']:.4f}"
    )
    print(f"Optimal Youden Threshold: {eval_res['youden_optimal_threshold']:.4f}")

    figures_dir = out_dir / "figures"
    plot_training_curves(history.to_dict(), figures_dir / "training_curves.png")
    plot_confusion_matrix(m["confusion_matrix"], figures_dir / "confusion_matrix.png")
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
        target_layer=cfg.xai.target_layer,
        num_samples=min(6, len(eval_records)),
    )

    if not args.skip_xai_eval and len(eval_records) > 0:
        faith_summary = {}
        for cam_method in ("gradcam", "gradcam++", "layercam"):
            faith_summary[cam_method] = evaluate_dataset_faithfulness(
                model=model,
                loader=eval_loader,
                target_layer=cfg.xai.target_layer,
                method=cam_method,
                max_samples=min(cfg.xai.faithfulness_eval_samples, len(eval_records)),
            )
        (out_dir / "faithfulness_summary.json").write_text(json.dumps(faith_summary, indent=2), encoding="utf-8")
        print(f"XAI Faithfulness summary saved to {out_dir / 'faithfulness_summary.json'}")

    if args.export_onnx:
        from pcos_xai.models.export import export_and_verify_onnx

        export_and_verify_onnx(
            checkpoint_path=Path(history.checkpoint_path),
            onnx_path=out_dir / "best_model.onnx",
            image_size=cfg.data.image_size,
        )

    print(f"\nAll training & XAI outputs saved under: {out_dir}")


if __name__ == "__main__":
    main()
