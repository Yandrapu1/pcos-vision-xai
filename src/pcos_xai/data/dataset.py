"""PyTorch Dataset and leak-free split builders for PCOS ultrasound classification."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from pcos_xai.config import ProjectConfig
from pcos_xai.data.audit import DataAuditReport, SampleRecord, scan_and_audit_dataset
from pcos_xai.data.preprocessing import build_transforms


class PCOSUltrasoundDataset(Dataset):
    """PyTorch Dataset returning (transformed_tensor, class_index)."""

    def __init__(self, records: list[SampleRecord], transform=None) -> None:
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        rec = self.records[idx]
        with Image.open(rec.path) as im:
            img = im.convert("RGB")
        if self.transform is not None:
            tensor = self.transform(img)
        else:
            arr = np.asarray(img, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(arr).permute(2, 0, 1)
        return tensor, rec.label_idx


@dataclass
class DataBundle:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    train_records: list[SampleRecord]
    val_records: list[SampleRecord]
    test_records: list[SampleRecord]
    audit_report: DataAuditReport
    class_weights: torch.Tensor


def _safe_stratified_split(
    records: list[SampleRecord],
    test_size: float,
    seed: int,
) -> tuple[list[SampleRecord], list[SampleRecord]]:
    if len(records) < 4 or test_size <= 0.0:
        return records, []
    labels = [r.label_idx for r in records]
    counts = Counter(labels)
    can_stratify = len(counts) > 1 and min(counts.values()) >= 2 and int(round(len(records) * test_size)) >= len(counts)
    stratify_arg = labels if can_stratify else None
    left, right = train_test_split(
        records,
        test_size=test_size,
        random_state=seed,
        stratify=stratify_arg,
    )
    return list(left), list(right)


def prepare_splits(
    records: list[SampleRecord],
    split_mode: str = "dedup_stratified",
    val_split: float = 0.15,
    test_split: float = 0.15,
    seed: int = 42,
) -> tuple[list[SampleRecord], list[SampleRecord], list[SampleRecord]]:
    """Split clean records into leak-free train, val, and test partitions."""
    if not records:
        raise ValueError("No valid ultrasound images found after auditing dataset.")

    has_original_test = any(r.original_split == "test" for r in records)
    has_original_train = any(r.original_split == "train" for r in records)

    if split_mode == "original_with_val" and has_original_train and has_original_test:
        test_records = [r for r in records if r.original_split == "test"]
        val_records = [r for r in records if r.original_split == "val"]
        train_pool = [r for r in records if r.original_split in ("train", "unsplit")]
        if not val_records:
            train_records, val_records = _safe_stratified_split(train_pool, val_split, seed)
        else:
            train_records = train_pool
        return train_records, val_records, test_records

    # Default: deduplicate entire clean pool first, then stratified split (train/val/test)
    holdout_ratio = min(max(val_split + test_split, 0.10), 0.50)
    train_records, temp_records = _safe_stratified_split(records, holdout_ratio, seed)
    if not temp_records:
        return train_records, [], []
    relative_test_ratio = test_split / (val_split + test_split)
    val_records, test_records = _safe_stratified_split(temp_records, relative_test_ratio, seed + 1)
    return train_records, val_records, test_records


def compute_class_weights(records: list[SampleRecord], num_classes: int = 2) -> torch.Tensor:
    """Inverse-frequency balanced class weights normalized around 1.0."""
    counts = Counter(r.label_idx for r in records)
    total = max(len(records), 1)
    weights = []
    for cls_idx in range(num_classes):
        cnt = max(counts.get(cls_idx, 1), 1)
        weights.append(total / (num_classes * cnt))
    return torch.tensor(weights, dtype=torch.float32)


def build_dataloaders(cfg: ProjectConfig) -> DataBundle:
    """Audit dataset, create leak-free splits, and return PyTorch DataLoaders."""
    records, audit_report = scan_and_audit_dataset(
        root_dir=cfg.data.data_dir,
        deduplicate_exact=cfg.data.deduplicate_exact,
        deduplicate_perceptual=cfg.data.deduplicate_perceptual,
        perceptual_hash_threshold=cfg.data.perceptual_hash_threshold,
    )

    train_records, val_records, test_records = prepare_splits(
        records=records,
        split_mode=cfg.data.split_mode,
        val_split=cfg.data.val_split,
        test_split=cfg.data.test_split,
        seed=cfg.seed,
    )

    train_tf, eval_tf = build_transforms(
        image_size=cfg.data.image_size,
        use_clahe=cfg.data.use_clahe,
        clahe_clip_limit=cfg.data.clahe_clip_limit,
        clahe_grid_size=cfg.data.clahe_grid_size,
    )

    train_ds = PCOSUltrasoundDataset(train_records, transform=train_tf)
    val_ds = PCOSUltrasoundDataset(val_records, transform=eval_tf)
    test_ds = PCOSUltrasoundDataset(test_records, transform=eval_tf)

    class_weights = compute_class_weights(train_records, num_classes=cfg.model.num_classes)

    sampler = None
    shuffle_train = True
    if cfg.data.use_weighted_sampler and train_records:
        sample_weights = [float(class_weights[r.label_idx]) for r in train_records]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
        shuffle_train = False

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.data.batch_size,
        shuffle=shuffle_train,
        sampler=sampler,
        num_workers=cfg.data.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.data.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.data.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=pin_memory,
    )

    return DataBundle(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        train_records=train_records,
        val_records=val_records,
        test_records=test_records,
        audit_report=audit_report,
        class_weights=class_weights,
    )
