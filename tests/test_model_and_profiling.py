"""Unit tests for MobileNetV2 wrapper, freezing, profiling, and ONNX export."""

from __future__ import annotations

from pathlib import Path

import torch

from pcos_xai.config import ProjectConfig
from pcos_xai.models.export import export_and_verify_onnx
from pcos_xai.models.mobilenetv2 import PCOSMobileNetV2, build_model
from pcos_xai.models.profiling import profile_model


def test_mobilenetv2_freeze_unfreeze_and_width_mult() -> None:
    model = PCOSMobileNetV2(num_classes=2, pretrained=False, width_mult=0.5, dropout=0.2)
    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    assert tuple(out.shape) == (2, 2)

    model.freeze_backbone()
    assert all(not p.requires_grad for p in model.features.parameters())
    assert all(p.requires_grad for p in model.classifier.parameters())

    model.unfreeze_from_block(12)
    assert all(not p.requires_grad for p in model.features[0].parameters())
    assert all(p.requires_grad for p in model.features[18].parameters())
    groups = model.parameter_groups(head_lr=1e-3, backbone_lr=1e-4)
    assert len(groups) == 2


def test_profile_model_and_onnx_parity(tmp_path: Path) -> None:
    model = build_model(backbone="mobilenet_v2", num_classes=2, pretrained=False, width_mult=1.0)
    profile = profile_model(model, image_size=224, device=torch.device("cpu"), warmup_runs=1, timed_runs=3)
    assert profile.total_params > 2_000_000
    assert profile.macs > 0
    assert profile.flops == profile.macs * 2
    assert profile.serialized_size_mb > 5.0
    assert profile.latency_mean_ms > 0.0

    ckpt_path = tmp_path / "test_model.pt"
    cfg = ProjectConfig()
    cfg.model.pretrained = False
    torch.save(
        {
            "epoch": 1,
            "model_state_dict": model.state_dict(),
            "config": cfg.to_dict(),
        },
        ckpt_path,
    )

    onnx_summary = export_and_verify_onnx(ckpt_path, tmp_path / "model.onnx", image_size=224)
    assert onnx_summary["parity_passed"] is True
    assert onnx_summary["max_abs_diff"] < 1e-4
