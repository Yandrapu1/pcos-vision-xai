"""Configuration management, reproducibility helpers, and device resolution."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


@dataclass
class DataConfig:
    data_dir: str = "data/raw"
    image_size: int = 224
    batch_size: int = 32
    num_workers: int = 0
    val_split: float = 0.15
    test_split: float = 0.15
    split_mode: str = "dedup_stratified"  # dedup_stratified | original_with_val
    deduplicate_exact: bool = True
    deduplicate_perceptual: bool = True
    perceptual_hash_threshold: int = 4
    use_clahe: bool = True
    clahe_clip_limit: float = 2.0
    clahe_grid_size: int = 8
    use_weighted_sampler: bool = False


@dataclass
class ModelConfig:
    backbone: str = "mobilenet_v2"
    pretrained: bool = True
    width_mult: float = 1.0
    dropout: float = 0.3
    num_classes: int = 2
    freeze_backbone_epochs: int = 3
    unfreeze_from_block: int = 10


@dataclass
class TrainingConfig:
    epochs: int = 20
    head_lr: float = 1e-3
    backbone_lr: float = 1.5e-4
    weight_decay: float = 1e-4
    loss_type: str = "cross_entropy"  # cross_entropy | focal
    label_smoothing: float = 0.05
    focal_gamma: float = 2.0
    use_class_weights: bool = True
    early_stopping_patience: int = 6
    use_amp: bool = True
    output_dir: str = "outputs/mobilenetv2_pcos"


@dataclass
class XAIConfig:
    method: str = "gradcam"  # gradcam | gradcam++ | layercam
    target_layer: str = "features.18"
    colormap: str = "jet"
    overlay_alpha: float = 0.45
    roi_threshold: float = 0.60
    faithfulness_eval_samples: int = 25


@dataclass
class ProjectConfig:
    seed: int = 42
    device: str = "auto"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    xai: XAIConfig = field(default_factory=XAIConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _merge_dataclass(cls: type[Any], values: dict[str, Any] | None) -> Any:
    if not values:
        return cls()
    valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
    filtered = {k: v for k, v in values.items() if k in valid_keys}
    return cls(**filtered)


def load_config(path: str | Path | None = None) -> ProjectConfig:
    """Load YAML config into strongly typed dataclasses."""
    if path is None:
        return ProjectConfig()
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}
    return ProjectConfig(
        seed=int(raw.get("seed", 42)),
        device=str(raw.get("device", "auto")),
        data=_merge_dataclass(DataConfig, raw.get("data")),
        model=_merge_dataclass(ModelConfig, raw.get("model")),
        training=_merge_dataclass(TrainingConfig, raw.get("training")),
        xai=_merge_dataclass(XAIConfig, raw.get("xai")),
    )


def save_config(cfg: ProjectConfig, path: str | Path) -> None:
    """Persist configuration to a YAML file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)


def resolve_device(device_pref: str = "auto") -> torch.device:
    """Resolve PyTorch execution device cleanly."""
    pref = device_pref.lower().strip()
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if pref == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    if pref == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        return torch.device("cpu")
    return torch.device(pref)


def seed_everything(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
