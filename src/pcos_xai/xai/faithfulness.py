"""Quantitative XAI faithfulness metrics: Deletion AUC, Insertion AUC, and Confidence Drop."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np
import torch
import torch.nn as nn

from pcos_xai.data.preprocessing import denormalize_tensor
from pcos_xai.xai.gradcam import CamExplainer


@dataclass
class FaithfulnessResult:
    fractions: list[float]
    deletion_probs: list[float]
    insertion_probs: list[float]
    deletion_auc: float
    insertion_auc: float
    confidence_drop_at_20pct: float
    base_confidence: float

    def to_dict(self) -> dict:
        return asdict(self)


def _blurred_baseline(tensor_chw: torch.Tensor) -> torch.Tensor:
    """Create a Gaussian-blurred baseline tensor preserving overall image luminance."""
    arr = tensor_chw.detach().cpu().permute(1, 2, 0).numpy()
    blurred = cv2.GaussianBlur(arr, (21, 21), sigmaX=7.0)
    return torch.from_numpy(blurred).permute(2, 0, 1).to(dtype=tensor_chw.dtype)


def evaluate_single_faithfulness(
    model: nn.Module,
    explainer: CamExplainer,
    input_tensor: torch.Tensor,
    target_class: int | None = None,
    method: str | None = None,
    steps: int = 10,
) -> FaithfulnessResult:
    """Compute Deletion AUC (lower=better) and Insertion AUC (higher=better) for one scan."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device

    if input_tensor.ndim == 4:
        tensor_chw = input_tensor[0].detach().cpu()
    else:
        tensor_chw = input_tensor.detach().cpu()

    orig_rgb = denormalize_tensor(tensor_chw)
    cam_res = explainer.explain(
        tensor_chw,
        original_rgb=orig_rgb,
        target_class=target_class,
        method=method,
    )
    target_idx = cam_res.target_idx
    heatmap = cam_res.heatmap  # H x W in [0, 1]

    _, h, w = tensor_chw.shape
    heatmap_resized = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LINEAR)
    sorted_indices = np.argsort(-heatmap_resized.reshape(-1))  # most salient first
    total_pixels = h * w

    baseline_chw = _blurred_baseline(tensor_chw)
    fractions = [round(i / steps, 4) for i in range(steps + 1)]
    deletion_batches: list[torch.Tensor] = []
    insertion_batches: list[torch.Tensor] = []

    flat_orig = tensor_chw.view(3, -1)
    flat_base = baseline_chw.view(3, -1)

    for frac in fractions:
        k = int(round(frac * total_pixels))
        top_k = sorted_indices[:k]

        del_img = flat_orig.clone()
        if k > 0:
            del_img[:, top_k] = flat_base[:, top_k]
        deletion_batches.append(del_img.view(3, h, w))

        ins_img = flat_base.clone()
        if k > 0:
            ins_img[:, top_k] = flat_orig[:, top_k]
        insertion_batches.append(ins_img.view(3, h, w))

    with torch.no_grad():
        del_logits = model(torch.stack(deletion_batches).to(device))
        ins_logits = model(torch.stack(insertion_batches).to(device))
        del_probs = torch.softmax(del_logits, dim=1)[:, target_idx].cpu().tolist()
        ins_probs = torch.softmax(ins_logits, dim=1)[:, target_idx].cpu().tolist()

    if was_training:
        model.train()

    x_axis = np.asarray(fractions, dtype=np.float64)
    del_auc = float(np.trapezoid(del_probs, x_axis) if hasattr(np, "trapezoid") else np.trapz(del_probs, x_axis))
    ins_auc = float(np.trapezoid(ins_probs, x_axis) if hasattr(np, "trapezoid") else np.trapz(ins_probs, x_axis))

    base_conf = float(del_probs[0])
    # Nearest step to 20%
    idx_20 = min(range(len(fractions)), key=lambda i: abs(fractions[i] - 0.20))
    drop_20 = max(0.0, base_conf - float(del_probs[idx_20]))

    return FaithfulnessResult(
        fractions=fractions,
        deletion_probs=[round(float(p), 5) for p in del_probs],
        insertion_probs=[round(float(p), 5) for p in ins_probs],
        deletion_auc=round(del_auc, 5),
        insertion_auc=round(ins_auc, 5),
        confidence_drop_at_20pct=round(drop_20, 5),
        base_confidence=round(base_conf, 5),
    )


def evaluate_dataset_faithfulness(
    model: nn.Module,
    loader,
    target_layer: str | None = None,
    method: str = "gradcam",
    max_samples: int = 25,
    steps: int = 10,
) -> dict:
    """Average Deletion AUC, Insertion AUC, and Top-20% Confidence Drop over test samples."""
    explainer = CamExplainer(model, target_layer=target_layer, method=method)
    del_aucs: list[float] = []
    ins_aucs: list[float] = []
    drops_20: list[float] = []

    count = 0
    for images, _labels in loader:
        for i in range(images.shape[0]):
            if count >= max_samples:
                break
            res = evaluate_single_faithfulness(
                model=model,
                explainer=explainer,
                input_tensor=images[i],
                method=method,
                steps=steps,
            )
            del_aucs.append(res.deletion_auc)
            ins_aucs.append(res.insertion_auc)
            drops_20.append(res.confidence_drop_at_20pct)
            count += 1
        if count >= max_samples:
            break

    if count == 0:
        return {
            "method": method,
            "samples_evaluated": 0,
            "mean_deletion_auc": 0.0,
            "mean_insertion_auc": 0.0,
            "mean_confidence_drop_20pct": 0.0,
        }

    return {
        "method": method,
        "target_layer": explainer.layer_name,
        "samples_evaluated": count,
        "mean_deletion_auc": round(float(np.mean(del_aucs)), 4),
        "std_deletion_auc": round(float(np.std(del_aucs)), 4),
        "mean_insertion_auc": round(float(np.mean(ins_aucs)), 4),
        "std_insertion_auc": round(float(np.std(ins_aucs)), 4),
        "mean_confidence_drop_20pct": round(float(np.mean(drops_20)), 4),
    }
