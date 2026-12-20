"""Benchmark MobileNetV2 against heavier backbones (EfficientNet-B0, ResNet50, DenseNet121)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from pcos_xai.config import load_config, resolve_device, seed_everything
from pcos_xai.data.dataset import build_dataloaders
from pcos_xai.evaluation.metrics import evaluate_classifier
from pcos_xai.evaluation.plots import plot_backbone_benchmark
from pcos_xai.models.mobilenetv2 import build_model
from pcos_xai.models.profiling import profile_model
from pcos_xai.training.trainer import TwoPhaseTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare MobileNetV2 against heavier CNN backbones.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/benchmark"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--backbones", nargs="+", default=["mobilenet_v2", "efficientnet_b0", "resnet50", "densenet121"])
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config if args.config.exists() else None)
    cfg.data.data_dir = args.data_dir
    cfg.training.epochs = args.epochs
    cfg.model.pretrained = not args.no_pretrained
    cfg.model.freeze_backbone_epochs = min(2, args.epochs)

    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    bundle = build_dataloaders(cfg)
    eval_loader = bundle.test_loader if len(bundle.test_records) > 0 else bundle.val_loader

    rows = []
    for backbone in args.backbones:
        print(f"\n=== Benchmarking Backbone: {backbone} ===")
        cfg.model.backbone = backbone
        model = build_model(
            backbone=backbone,
            num_classes=cfg.model.num_classes,
            pretrained=cfg.model.pretrained,
            dropout=cfg.model.dropout,
        ).to(device)
        profile = profile_model(model, image_size=cfg.data.image_size, device=device, warmup_runs=3, timed_runs=15)
        trainer = TwoPhaseTrainer(model=model, cfg=cfg, device=device, class_weights=bundle.class_weights)
        trainer.fit(
            train_loader=bundle.train_loader,
            val_loader=bundle.val_loader,
            output_dir=args.output_dir / backbone,
        )
        eval_res = evaluate_classifier(model, eval_loader, device=device)
        m = eval_res["metrics"]
        rows.append(
            {
                "backbone": backbone,
                "total_params": profile.total_params,
                "total_params_m": round(profile.total_params / 1e6, 2),
                "size_mb": profile.serialized_size_mb,
                "gflops": profile.gflops,
                "latency_mean_ms": profile.latency_mean_ms,
                "accuracy": m["accuracy"],
                "sensitivity": m["sensitivity_recall"],
                "specificity": m["specificity"],
                "f1_score": m["f1_score"],
                "roc_auc": m["roc_auc"],
            }
        )

    df = pd.DataFrame(rows)
    csv_path = args.output_dir / "benchmark_results.csv"
    df.to_csv(csv_path, index=False)
    plot_backbone_benchmark(df, args.output_dir / "backbone_benchmark.png")
    print(f"\nBenchmark table saved to {csv_path}:\n")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
