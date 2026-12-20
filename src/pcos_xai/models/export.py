"""ONNX model export and numerical parity verification with onnxruntime."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from pcos_xai.training.trainer import load_checkpoint


def export_and_verify_onnx(
    checkpoint_path: Path,
    onnx_path: Path,
    image_size: int = 224,
    opset_version: int = 17,
) -> dict:
    """Export PyTorch checkpoint to ONNX and verify output parity."""
    model, _ = load_checkpoint(checkpoint_path, device="cpu")
    model.eval()
    dummy = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs = dict(
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["ultrasound_image"],
        output_names=["logits"],
        dynamic_axes={"ultrasound_image": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )
    try:
        torch.onnx.export(model, dummy, str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, str(onnx_path), **export_kwargs)

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    with torch.no_grad():
        torch_out = model(dummy).numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = session.run(["logits"], {"ultrasound_image": dummy.numpy()})[0]
    max_abs_diff = float(np.max(np.abs(torch_out - ort_out)))

    summary = {
        "onnx_path": str(onnx_path),
        "onnx_size_mb": round(onnx_path.stat().st_size / (1024.0 * 1024.0), 3),
        "opset_version": opset_version,
        "max_abs_diff": max_abs_diff,
        "parity_passed": max_abs_diff < 1e-4,
    }
    onnx_path.with_suffix(".verification.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"ONNX exported -> {onnx_path} ({summary['onnx_size_mb']} MB) | "
        f"max_abs_diff={max_abs_diff:.2e} | parity_passed={summary['parity_passed']}"
    )
    return summary
