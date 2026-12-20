"""Loss functions for imbalanced medical ultrasound classification."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Multi-class Focal Loss with optional class weights and label smoothing."""

    def __init__(
        self,
        gamma: float = 2.0,
        weight: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        if weight is not None:
            self.register_buffer("weight", weight.float())
        else:
            self.weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits,
            targets,
            weight=self.weight,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        pt = torch.exp(-F.cross_entropy(logits, targets, reduction="none"))
        focal_term = (1.0 - pt).pow(self.gamma)
        return (focal_term * ce).mean()


def build_criterion(
    loss_type: str = "cross_entropy",
    class_weights: torch.Tensor | None = None,
    label_smoothing: float = 0.05,
    focal_gamma: float = 2.0,
    device: torch.device | str = "cpu",
) -> nn.Module:
    """Create training loss module placed on the target device."""
    weights = class_weights.to(device) if class_weights is not None else None
    key = loss_type.lower().strip()
    if key == "focal":
        return FocalLoss(gamma=focal_gamma, weight=weights, label_smoothing=label_smoothing).to(device)
    if key == "cross_entropy":
        return nn.CrossEntropyLoss(weight=weights, label_smoothing=label_smoothing).to(device)
    raise ValueError(f"Unsupported loss_type '{loss_type}'. Use 'cross_entropy' or 'focal'.")
