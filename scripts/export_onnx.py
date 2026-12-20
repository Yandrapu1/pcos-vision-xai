"""CLI wrapper to export trained PCOS MobileNetV2 checkpoint to ONNX."""

from __future__ import annotations

import argparse
from pathlib import Path

from pcos_xai.models.export import export_and_verify_onnx


def main() -> None:
    parser = argparse.ArgumentParser(description="Export trained PCOS MobileNetV2 model to ONNX.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/mobilenetv2_pcos/best_model.onnx"))
    parser.add_argument("--image-size", type=int, default=224)
    args = parser.parse_args()
    export_and_verify_onnx(args.checkpoint, args.output, image_size=args.image_size)


if __name__ == "__main__":
    main()
