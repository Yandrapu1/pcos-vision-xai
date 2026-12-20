"""Lightweight MobileNetV2 and comparison backbone wrappers for PCOS detection."""

from __future__ import annotations

import warnings

import torch
import torch.nn as nn
from torchvision import models


class PCOSMobileNetV2(nn.Module):
    """MobileNetV2 classifier with explicit feature/classifier separation for Grad-CAM."""

    def __init__(
        self,
        num_classes: int = 2,
        pretrained: bool = True,
        width_mult: float = 1.0,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.backbone_name = "mobilenet_v2"
        self.num_classes = num_classes
        self.width_mult = width_mult

        weights = None
        if pretrained:
            if abs(width_mult - 1.0) < 1e-6:
                weights = models.MobileNet_V2_Weights.DEFAULT
            else:
                warnings.warn(
                    f"ImageNet pretrained weights in torchvision require width_mult=1.0 "
                    f"(got {width_mult}). Initializing with random weights.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        try:
            base = models.mobilenet_v2(weights=weights, width_mult=width_mult)
        except Exception as exc:  # Offline / download failure graceful fallback
            warnings.warn(
                f"Could not load pretrained MobileNetV2 weights ({exc}); falling back to random init.",
                RuntimeWarning,
                stacklevel=2,
            )
            base = models.mobilenet_v2(weights=None, width_mult=width_mult)

        in_features = base.classifier[1].in_features
        self.features = base.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def freeze_backbone(self) -> None:
        """Freeze all convolutional feature extraction blocks (Phase 1 warmup)."""
        for param in self.features.parameters():
            param.requires_grad = False
        for param in self.classifier.parameters():
            param.requires_grad = True

    def unfreeze_from_block(self, start_block: int = 10) -> None:
        """Unfreeze top MobileNetV2 inverted residual blocks (0..18) for fine-tuning."""
        total_blocks = len(self.features)
        clamped = max(0, min(start_block, total_blocks))
        for idx, block in enumerate(self.features):
            trainable = idx >= clamped
            for param in block.parameters():
                param.requires_grad = trainable
        for param in self.classifier.parameters():
            param.requires_grad = True

    def parameter_groups(self, head_lr: float, backbone_lr: float) -> list[dict]:
        """Differential learning rate groups for classifier head vs fine-tuned backbone."""
        backbone_params = [p for p in self.features.parameters() if p.requires_grad]
        head_params = [p for p in self.classifier.parameters() if p.requires_grad]
        groups: list[dict] = []
        if backbone_params:
            groups.append({"params": backbone_params, "lr": backbone_lr})
        if head_params:
            groups.append({"params": head_params, "lr": head_lr})
        return groups


class ComparisonBackbone(nn.Module):
    """Unified wrapper for heavier benchmark models (ResNet50, EfficientNet-B0, DenseNet121)."""

    def __init__(self, backbone_name: str, num_classes: int = 2, pretrained: bool = True, dropout: float = 0.3) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.num_classes = num_classes
        name = backbone_name.lower()

        if name == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            net = _load_safe(models.resnet50, weights)
            in_feat = net.fc.in_features
            net.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_feat, num_classes))
            self.net = net
            self.default_target_layer = "net.layer4"
        elif name == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            net = _load_safe(models.efficientnet_b0, weights)
            in_feat = net.classifier[1].in_features
            net.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_feat, num_classes))
            self.net = net
            self.default_target_layer = "net.features.8"
        elif name == "densenet121":
            weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
            net = _load_safe(models.densenet121, weights)
            in_feat = net.classifier.in_features
            net.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_feat, num_classes))
            self.net = net
            self.default_target_layer = "net.features.denseblock4"
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def freeze_backbone(self) -> None:
        for name, param in self.net.named_parameters():
            is_head = name.startswith(("fc.", "classifier."))
            param.requires_grad = is_head

    def unfreeze_from_block(self, start_block: int = 0) -> None:  # noqa: ARG002
        for param in self.net.parameters():
            param.requires_grad = True

    def parameter_groups(self, head_lr: float, backbone_lr: float) -> list[dict]:
        head_params, body_params = [], []
        for name, param in self.net.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith(("fc.", "classifier.")):
                head_params.append(param)
            else:
                body_params.append(param)
        groups: list[dict] = []
        if body_params:
            groups.append({"params": body_params, "lr": backbone_lr})
        if head_params:
            groups.append({"params": head_params, "lr": head_lr})
        return groups


def _load_safe(builder, weights):
    try:
        return builder(weights=weights)
    except Exception as exc:
        warnings.warn(f"Pretrained weights unavailable ({exc}); using random init.", RuntimeWarning, stacklevel=2)
        return builder(weights=None)


def build_model(
    backbone: str = "mobilenet_v2",
    num_classes: int = 2,
    pretrained: bool = True,
    width_mult: float = 1.0,
    dropout: float = 0.3,
) -> nn.Module:
    """Factory returning MobileNetV2 (primary) or comparison backbone."""
    key = backbone.lower().strip()
    if key == "mobilenet_v2":
        return PCOSMobileNetV2(
            num_classes=num_classes,
            pretrained=pretrained,
            width_mult=width_mult,
            dropout=dropout,
        )
    return ComparisonBackbone(
        backbone_name=key,
        num_classes=num_classes,
        pretrained=pretrained,
        dropout=dropout,
    )
