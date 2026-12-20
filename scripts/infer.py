"""Single-image or folder CLI inference with Grad-CAM overlays and clinical report export."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from pcos_xai.config import resolve_device
from pcos_xai.data.audit import IMAGE_EXTENSIONS
from pcos_xai.data.preprocessing import CLAHETransform, build_transforms
from pcos_xai.reporting.clinical_report import save_clinical_report
from pcos_xai.training.trainer import load_checkpoint
from pcos_xai.xai.faithfulness import evaluate_single_faithfulness
from pcos_xai.xai.gradcam import CamExplainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PCOS MobileNetV2 + Grad-CAM inference on ultrasound images.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help="Path to an image file or directory of images.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/inference"))
    parser.add_argument("--method", choices=["gradcam", "gradcam++", "layercam"], default="gradcam")
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--faithfulness", action="store_true", help="Compute per-image Deletion/Insertion faithfulness.")
    args = parser.parse_args()

    device = resolve_device("auto")
    model, ckpt = load_checkpoint(args.checkpoint, device=device)
    data_cfg = ckpt.get("config", {}).get("data", {})
    xai_cfg = ckpt.get("config", {}).get("xai", {})
    model_profile = ckpt.get("metadata", {}).get("model_profile")

    image_size = int(data_cfg.get("image_size", 224))
    use_clahe = bool(data_cfg.get("use_clahe", True))
    clip_limit = float(data_cfg.get("clahe_clip_limit", 2.0))
    grid_size = int(data_cfg.get("clahe_grid_size", 8))

    _, eval_tf = build_transforms(
        image_size=image_size,
        use_clahe=use_clahe,
        clahe_clip_limit=clip_limit,
        clahe_grid_size=grid_size,
    )
    clahe = CLAHETransform(clip_limit=clip_limit, grid_size=grid_size)
    explainer = CamExplainer(model, target_layer=xai_cfg.get("target_layer", "features.18"), method=args.method)

    if args.input.is_file():
        image_paths = [args.input]
    elif args.input.is_dir():
        image_paths = sorted(p for p in args.input.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    else:
        raise FileNotFoundError(f"Input path not found: {args.input}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for img_path in image_paths:
        with Image.open(img_path) as im:
            orig_pil = im.convert("RGB")
        orig_resized = orig_pil.resize((image_size, image_size))
        orig_rgb = np.asarray(orig_resized)
        enh_rgb = np.asarray(clahe(orig_resized)) if use_clahe else orig_rgb
        tensor = eval_tf(orig_pil)

        cam_res = explainer.explain(tensor, orig_rgb, method=args.method)
        faith_dict = None
        if args.faithfulness:
            faith_res = evaluate_single_faithfulness(model, explainer, tensor, method=args.method, steps=10)
            faith_dict = faith_res.to_dict()

        stem = img_path.stem
        Image.fromarray(cam_res.overlay_rgb).save(args.output_dir / f"{stem}_{args.method}_overlay.png")
        Image.fromarray(cam_res.roi_overlay_rgb).save(args.output_dir / f"{stem}_{args.method}_roi.png")
        html_path, _ = save_clinical_report(
            output_prefix=args.output_dir / f"{stem}_report",
            sample_name=img_path.name,
            original_rgb=orig_rgb,
            enhanced_rgb=enh_rgb,
            cam_result=cam_res,
            threshold=args.threshold,
            faithfulness_summary=faith_dict,
            model_profile=model_profile,
        )

        p_pcos = cam_res.probabilities.get("infected", 0.0)
        print(
            f"{img_path.name}: {cam_res.predicted_display} | "
            f"P(PCOS)={p_pcos:.4f} | ROI boxes={len(cam_res.roi_boxes)} | "
            f"Report={html_path}"
        )


if __name__ == "__main__":
    main()
