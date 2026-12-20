"""Pure-PyTorch Grad-CAM, Grad-CAM++, and LayerCAM engine with ROI extraction."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pcos_xai import CLASS_DISPLAY_NAMES, IDX_TO_CLASS

_COLORMAPS: dict[str, int] = {
    "jet": cv2.COLORMAP_JET,
    "inferno": cv2.COLORMAP_INFERNO,
    "viridis": cv2.COLORMAP_VIRIDIS,
    "turbo": cv2.COLORMAP_TURBO,
    "hot": cv2.COLORMAP_HOT,
}


@dataclass
class CamResult:
    method: str
    target_layer: str
    predicted_idx: int
    predicted_class: str
    predicted_display: str
    target_idx: int
    probabilities: dict[str, float]
    heatmap: np.ndarray  # H x W float32 in [0, 1]
    overlay_rgb: np.ndarray  # H x W x 3 uint8
    roi_overlay_rgb: np.ndarray  # H x W x 3 uint8
    roi_boxes: list[tuple[int, int, int, int]] = field(default_factory=list)
    high_activation_area_pct: float = 0.0


def resolve_target_layer(model: nn.Module, target_layer: str | None = None) -> tuple[str, nn.Module]:
    """Resolve dotted module path (e.g. 'features.18') on any supported backbone."""
    if target_layer:
        try:
            module = model.get_submodule(target_layer)
            return target_layer, module
        except AttributeError:
            pass

    if hasattr(model, "default_target_layer"):
        default_name = getattr(model, "default_target_layer")
        return default_name, model.get_submodule(default_name)

    if hasattr(model, "features") and isinstance(model.features, nn.Sequential):
        last_idx = len(model.features) - 1
        name = f"features.{last_idx}"
        return name, model.features[last_idx]

    last_conv_name, last_conv_mod = None, None
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Conv2d):
            last_conv_name, last_conv_mod = name, mod
    if last_conv_mod is not None and last_conv_name is not None:
        return last_conv_name, last_conv_mod

    raise ValueError("Could not automatically locate a convolutional target layer for CAM.")


def heatmap_to_overlay(
    rgb_uint8: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    colormap: str = "jet",
) -> np.ndarray:
    """Blend a normalized [0, 1] CAM heatmap onto an RGB uint8 ultrasound image."""
    h, w = rgb_uint8.shape[:2]
    resized_map = cv2.resize(heatmap.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    resized_map = np.clip(resized_map, 0.0, 1.0)
    map_uint8 = np.uint8(resized_map * 255.0)
    cmap_code = _COLORMAPS.get(colormap.lower(), cv2.COLORMAP_JET)
    colored_bgr = cv2.applyColorMap(map_uint8, cmap_code)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * rgb_uint8.astype(np.float32) + alpha * colored_rgb.astype(np.float32)
    return np.clip(blended, 0.0, 255.0).round().astype(np.uint8)


def extract_roi_overlay(
    rgb_uint8: np.ndarray,
    heatmap: np.ndarray,
    threshold: float = 0.60,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]], float]:
    """Highlight high-salience ovarian regions with contours and bounding boxes."""
    h, w = rgb_uint8.shape[:2]
    resized_map = cv2.resize(heatmap.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    resized_map = np.clip(resized_map, 0.0, 1.0)
    mask = (resized_map >= threshold).astype(np.uint8) * 255
    area_pct = float((mask > 0).mean() * 100.0)

    annotated = rgb_uint8.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[tuple[int, int, int, int]] = []
    min_area = max(16, int(0.005 * h * w))

    for cnt in contours:
        if cv2.contourArea(cnt) < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        boxes.append((int(x), int(y), int(bw), int(bh)))
        cv2.drawContours(annotated, [cnt], -1, (0, 255, 180), 2)
        cv2.rectangle(annotated, (x, y), (x + bw, y + bh), (255, 215, 0), 2)

    return annotated, boxes, round(area_pct, 2)


class CamExplainer:
    """Unified Grad-CAM, Grad-CAM++, and LayerCAM explainer using tensor gradient hooks."""

    SUPPORTED_METHODS = ("gradcam", "gradcam++", "layercam")

    def __init__(
        self,
        model: nn.Module,
        target_layer: str | None = None,
        method: str = "gradcam",
    ) -> None:
        self.model = model
        self.method = method.lower().strip()
        if self.method not in self.SUPPORTED_METHODS:
            raise ValueError(f"Unsupported CAM method '{method}'. Choose from {self.SUPPORTED_METHODS}.")
        self.layer_name, self.target_module = resolve_target_layer(model, target_layer)
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None

    def _compute_cam_weights_and_map(
        self,
        activations: torch.Tensor,
        gradients: torch.Tensor,
        method: str,
    ) -> torch.Tensor:
        # activations, gradients: (1, C, H, W)
        act = activations[0]
        grad = gradients[0]

        if method == "gradcam":
            weights = grad.mean(dim=(1, 2), keepdim=True)  # (C, 1, 1)
            cam = (weights * act).sum(dim=0)
            return F.relu(cam)

        if method == "gradcam++":
            grad_2 = grad.pow(2)
            grad_3 = grad.pow(3)
            sum_act_grad3 = (act * grad_3).sum(dim=(1, 2), keepdim=True)
            denom = 2.0 * grad_2 + sum_act_grad3 + 1e-7
            alpha = grad_2 / denom
            alpha = torch.where(grad != 0, alpha, torch.zeros_like(alpha))
            positive_grad = F.relu(grad)
            weights = (alpha * positive_grad).sum(dim=(1, 2), keepdim=True)
            cam = (weights * act).sum(dim=0)
            return F.relu(cam)

        # LayerCAM: spatial pixel-wise positive gradient weighting
        cam = (F.relu(grad) * act).sum(dim=0)
        return F.relu(cam)

    def explain(
        self,
        input_tensor: torch.Tensor,
        original_rgb: np.ndarray,
        target_class: int | None = None,
        method: str | None = None,
        alpha: float = 0.45,
        colormap: str = "jet",
        roi_threshold: float = 0.60,
    ) -> CamResult:
        """Compute CAM saliency heatmap and overlays for a single preprocessed tensor."""
        active_method = (method or self.method).lower().strip()
        if active_method not in self.SUPPORTED_METHODS:
            raise ValueError(f"Unsupported CAM method '{active_method}'.")

        was_training = self.model.training
        self.model.eval()

        if input_tensor.ndim == 3:
            input_batch = input_tensor.unsqueeze(0)
        else:
            input_batch = input_tensor[:1]

        device = next(self.model.parameters()).device
        x = input_batch.to(device).clone().detach().requires_grad_(True)

        self._activations = None
        self._gradients = None

        def _save_grad(grad: torch.Tensor) -> None:
            self._gradients = grad.detach()

        def _forward_hook(_mod: nn.Module, _inp: tuple, out: torch.Tensor) -> None:
            self._activations = out
            if out.requires_grad:
                out.register_hook(_save_grad)

        handle = self.target_module.register_forward_hook(_forward_hook)
        try:
            self.model.zero_grad(set_to_none=True)
            logits = self.model(x)
            probs = torch.softmax(logits, dim=1)[0].detach().cpu()
            pred_idx = int(torch.argmax(probs).item())
            chosen_target = pred_idx if target_class is None else int(target_class)

            score = logits[0, chosen_target]
            score.backward()

            if self._activations is None or self._gradients is None:
                raise RuntimeError(
                    f"CAM hooks failed to capture activations/gradients at '{self.layer_name}'."
                )

            raw_cam = self._compute_cam_weights_and_map(
                self._activations.detach(),
                self._gradients,
                active_method,
            )
            cam_min, cam_max = raw_cam.min(), raw_cam.max()
            if (cam_max - cam_min) > 1e-8:
                norm_cam = (raw_cam - cam_min) / (cam_max - cam_min)
            else:
                norm_cam = torch.zeros_like(raw_cam)

            h, w = original_rgb.shape[:2]
            upsampled = F.interpolate(
                norm_cam.unsqueeze(0).unsqueeze(0),
                size=(h, w),
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            heatmap = np.clip(upsampled.cpu().numpy().astype(np.float32), 0.0, 1.0)
        finally:
            handle.remove()
            self._activations = None
            self._gradients = None
            if was_training:
                self.model.train()

        overlay = heatmap_to_overlay(original_rgb, heatmap, alpha=alpha, colormap=colormap)
        roi_overlay, boxes, area_pct = extract_roi_overlay(original_rgb, heatmap, threshold=roi_threshold)

        pred_name = IDX_TO_CLASS.get(pred_idx, f"class_{pred_idx}")
        prob_dict = {
            IDX_TO_CLASS.get(i, f"class_{i}"): round(float(probs[i].item()), 6)
            for i in range(probs.numel())
        }

        return CamResult(
            method=active_method,
            target_layer=self.layer_name,
            predicted_idx=pred_idx,
            predicted_class=pred_name,
            predicted_display=CLASS_DISPLAY_NAMES.get(pred_name, pred_name),
            target_idx=chosen_target,
            probabilities=prob_dict,
            heatmap=heatmap,
            overlay_rgb=overlay,
            roi_overlay_rgb=roi_overlay,
            roi_boxes=boxes,
            high_activation_area_pct=area_pct,
        )
