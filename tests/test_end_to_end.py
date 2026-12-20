"""End-to-end integration test on synthetic ovarian ultrasound scans."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from PIL import Image


def test_end_to_end_pipeline_smoke(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    data_dir = tmp_path / "demo_data"
    out_dir = tmp_path / "run_out"
    infer_dir = tmp_path / "infer_out"

    # 1. Generate synthetic ultrasound dataset
    subprocess.run(
        [
            sys.executable,
            str(project_root / "scripts" / "generate_demo_data.py"),
            "--out-dir",
            str(data_dir),
            "--train-per-class",
            "8",
            "--test-per-class",
            "4",
        ],
        check=True,
        cwd=str(project_root),
    )

    # 2. Train for 2 epochs (head warmup + 1 fine-tune epoch) without pretrained download
    subprocess.run(
        [
            sys.executable,
            str(project_root / "scripts" / "train.py"),
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(out_dir),
            "--epochs",
            "2",
            "--batch-size",
            "4",
            "--no-pretrained",
            "--export-onnx",
        ],
        check=True,
        cwd=str(project_root),
    )

    expected_artifacts = [
        out_dir / "best_model.pt",
        out_dir / "best_model.onnx",
        out_dir / "best_model.verification.json",
        out_dir / "audit_report.json",
        out_dir / "model_profile.json",
        out_dir / "history.json",
        out_dir / "evaluation_summary.json",
        out_dir / "faithfulness_summary.json",
        out_dir / "figures" / "training_curves.png",
        out_dir / "figures" / "confusion_matrix.png",
        out_dir / "figures" / "roc_pr_curves.png",
        out_dir / "figures" / "xai_comparison_grid.png",
    ]
    for artifact in expected_artifacts:
        assert artifact.exists(), f"Missing expected training artifact: {artifact}"
        assert artifact.stat().st_size > 0

    # 3. Single-image inference + Grad-CAM++ + clinical HTML report
    sample_img = next((data_dir / "test" / "infected").glob("*.png"))
    subprocess.run(
        [
            sys.executable,
            str(project_root / "scripts" / "infer.py"),
            "--checkpoint",
            str(out_dir / "best_model.pt"),
            "--input",
            str(sample_img),
            "--output-dir",
            str(infer_dir),
            "--method",
            "gradcam++",
            "--faithfulness",
        ],
        check=True,
        cwd=str(project_root),
    )

    stem = sample_img.stem
    assert (infer_dir / f"{stem}_gradcam++_overlay.png").exists()
    assert (infer_dir / f"{stem}_gradcam++_roi.png").exists()
    assert (infer_dir / f"{stem}_report.html").exists()
    assert (infer_dir / f"{stem}_report.json").exists()
    with Image.open(infer_dir / f"{stem}_gradcam++_overlay.png") as im:
        assert im.size == (224, 224)
