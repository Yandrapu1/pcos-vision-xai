"""Ultrasound preprocessing (CLAHE enhancement) and PyTorch transform builders."""

from __future__ import annotations

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class CLAHETransform:
    """Apply Contrast Limited Adaptive Histogram Equalization on LAB luminance channel.

    Enhances subtle follicle boundaries in ovarian ultrasound scans while keeping
    structural geometry intact.
    """

    def __init__(self, clip_limit: float = 2.0, grid_size: int = 8) -> None:
        self.clip_limit = clip_limit
        self.grid_size = grid_size

    def __call__(self, img: Image.Image) -> Image.Image:
        rgb = np.asarray(img.convert("RGB"))
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(
            clipLimit=self.clip_limit,
            tileGridSize=(self.grid_size, self.grid_size),
        )
        l_eq = clahe.apply(l_chan)
        merged = cv2.merge((l_eq, a_chan, b_chan))
        enhanced_rgb = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
        return Image.fromarray(enhanced_rgb)

    def __repr__(self) -> str:
        return f"CLAHETransform(clip_limit={self.clip_limit}, grid_size={self.grid_size})"


def build_transforms(
    image_size: int = 224,
    use_clahe: bool = True,
    clahe_clip_limit: float = 2.0,
    clahe_grid_size: int = 8,
) -> tuple[transforms.Compose, transforms.Compose]:
    """Return (train_transform, eval_transform) pipelines."""
    pre_steps: list[object] = []
    if use_clahe:
        pre_steps.append(CLAHETransform(clip_limit=clahe_clip_limit, grid_size=clahe_grid_size))

    train_tf = transforms.Compose(
        [
            *pre_steps,
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            transforms.ColorJitter(brightness=0.12, contrast=0.12),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    eval_tf = transforms.Compose(
        [
            *pre_steps,
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    return train_tf, eval_tf


def denormalize_tensor(tensor: torch.Tensor) -> np.ndarray:
    """Convert normalized CHW tensor back to uint8 HWC RGB array in [0, 255]."""
    if tensor.ndim == 4:
        tensor = tensor[0]
    arr = tensor.detach().cpu().clone()
    mean = torch.tensor(IMAGENET_MEAN, dtype=arr.dtype).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=arr.dtype).view(3, 1, 1)
    arr = (arr * std + mean).clamp(0.0, 1.0)
    hwc = arr.permute(1, 2, 0).numpy()
    return (hwc * 255.0).round().astype(np.uint8)
