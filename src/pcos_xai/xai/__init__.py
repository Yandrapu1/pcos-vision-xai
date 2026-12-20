"""Explainable AI (Grad-CAM, Grad-CAM++, LayerCAM) and quantitative faithfulness evaluation."""

from pcos_xai.xai.faithfulness import FaithfulnessResult, evaluate_dataset_faithfulness, evaluate_single_faithfulness
from pcos_xai.xai.gradcam import (
    CamExplainer,
    CamResult,
    extract_roi_overlay,
    heatmap_to_overlay,
    resolve_target_layer,
)

__all__ = [
    "CamExplainer",
    "CamResult",
    "FaithfulnessResult",
    "evaluate_dataset_faithfulness",
    "evaluate_single_faithfulness",
    "extract_roi_overlay",
    "heatmap_to_overlay",
    "resolve_target_layer",
]
