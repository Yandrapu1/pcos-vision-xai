"""Unit tests for Grad-CAM, Grad-CAM++, LayerCAM, ROI extraction, and Faithfulness."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from pcos_xai.models.mobilenetv2 import PCOSMobileNetV2
from pcos_xai.xai.faithfulness import evaluate_single_faithfulness
from pcos_xai.xai.gradcam import CamExplainer


@pytest.mark.parametrize("method", ["gradcam", "gradcam++", "layercam"])
def test_cam_methods_work_even_with_frozen_backbone(method: str) -> None:
    model = PCOSMobileNetV2(num_classes=2, pretrained=False)
    model.freeze_backbone()  # Ensures tensor hook works via input requires_grad_(True)
    model.eval()

    explainer = CamExplainer(model, target_layer="features.18", method=method)
    tensor = torch.randn(3, 224, 224)
    orig_rgb = np.random.default_rng(42).integers(0, 255, size=(224, 224, 3), dtype=np.uint8)

    res = explainer.explain(tensor, orig_rgb, method=method, roi_threshold=0.5)
    assert res.method == method
    assert res.target_layer == "features.18"
    assert res.heatmap.shape == (224, 224)
    assert float(res.heatmap.min()) >= 0.0
    assert float(res.heatmap.max()) <= 1.0 + 1e-6
    assert res.overlay_rgb.shape == (224, 224, 3)
    assert res.roi_overlay_rgb.shape == (224, 224, 3)
    assert abs(sum(res.probabilities.values()) - 1.0) < 1e-3


def test_single_faithfulness_metrics() -> None:
    model = PCOSMobileNetV2(num_classes=2, pretrained=False)
    model.eval()
    explainer = CamExplainer(model, target_layer="features.18", method="gradcam")
    tensor = torch.randn(3, 224, 224)

    faith = evaluate_single_faithfulness(model, explainer, tensor, steps=5)
    assert len(faith.fractions) == 6
    assert 0.0 <= faith.deletion_auc <= 1.0
    assert 0.0 <= faith.insertion_auc <= 1.0
    assert 0.0 <= faith.confidence_drop_at_20pct <= 1.0
