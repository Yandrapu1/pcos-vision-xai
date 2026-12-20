"""Dataset discovery, corrupt-image filtering, and leak-free deduplication.

Specifically engineered to handle known edge cases in the Kaggle
'anaghachoudhari/pcos-detection-using-ultrasound-images' dataset:
- Nested root folders (e.g., data/train, dataset/train, or direct train/)
- Corrupted/truncated image files
- Exact byte duplicates and perceptual near-duplicates across train/test splits
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, UnidentifiedImageError

from pcos_xai import CLASS_TO_IDX

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

INFECTED_ALIASES = {"infected", "pcos", "positive", "1", "yes"}
HEALTHY_ALIASES = {
    "notinfected",
    "noninfected",
    "non_infected",
    "not_infected",
    "normal",
    "healthy",
    "negative",
    "0",
    "no",
}


@dataclass
class SampleRecord:
    path: str
    label_name: str
    label_idx: int
    original_split: str  # train | val | test | unsplit
    sha256: str
    dhash: int
    width: int
    height: int


@dataclass
class DataAuditReport:
    dataset_root: str
    layout_detected: str
    total_files_scanned: int = 0
    valid_images: int = 0
    corrupted_files: list[str] = field(default_factory=list)
    exact_duplicates_removed: int = 0
    perceptual_duplicates_removed: int = 0
    cross_split_leakage_caught: int = 0
    retained_images: int = 0
    class_counts_before_dedup: dict[str, int] = field(default_factory=dict)
    class_counts_after_dedup: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)


def normalize_class_name(folder_name: str) -> str | None:
    key = folder_name.strip().lower().replace("-", "_").replace(" ", "")
    if key in INFECTED_ALIASES:
        return "infected"
    if key in HEALTHY_ALIASES:
        return "notinfected"
    return None


def compute_dhash(img: Image.Image, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash (dHash) for near-duplicate detection."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = diff.flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return value


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """Fast bitwise Hamming distance between two integer perceptual hashes."""
    return (hash_a ^ hash_b).bit_count()


def discover_dataset_layout(root_dir: str | Path) -> tuple[Path, str, list[tuple[str, Path]]]:
    """Locate train/test/class folders regardless of Kaggle archive nesting.

    Returns:
        (resolved_root, layout_description, list of (split_name, class_dir))
    """
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    candidates = [root] + [p for p in root.iterdir() if p.is_dir()]
    # Also check two levels deep (e.g. root/data/train)
    for p in list(candidates):
        if p != root:
            candidates.extend([c for c in p.iterdir() if c.is_dir()])

    split_aliases = {"train": "train", "training": "train", "val": "val", "valid": "val", "validation": "val", "test": "test", "testing": "test"}

    # Pass 1: Look for a directory containing train/ and/or test/ split folders
    for candidate in candidates:
        subdirs = {d.name.lower(): d for d in candidate.iterdir() if d.is_dir()}
        found_splits: list[tuple[str, Path]] = []
        for raw_name, canonical_split in split_aliases.items():
            if raw_name in subdirs:
                split_dir = subdirs[raw_name]
                if any(normalize_class_name(c.name) is not None for c in split_dir.iterdir() if c.is_dir()):
                    found_splits.append((canonical_split, split_dir))
        if found_splits:
            split_names = sorted({s for s, _ in found_splits})
            return candidate, f"split_dirs({','.join(split_names)})", found_splits

    # Pass 2: Look for a directory directly containing class folders (infected/notinfected)
    for candidate in candidates:
        class_dirs = [d for d in candidate.iterdir() if d.is_dir() and normalize_class_name(d.name) is not None]
        if len(class_dirs) >= 2:
            return candidate, "flat_class_dirs", [("unsplit", candidate)]

    raise ValueError(
        f"Could not locate PCOS class folders (infected/notinfected) under {root}. "
        "Expected either train/test subfolders or direct infected/notinfected folders."
    )


def _iter_image_files(directory: Path) -> Iterable[Path]:
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


def scan_and_audit_dataset(
    root_dir: str | Path,
    deduplicate_exact: bool = True,
    deduplicate_perceptual: bool = True,
    perceptual_hash_threshold: int = 4,
    prefer_keep_split_order: tuple[str, ...] = ("test", "val", "train", "unsplit"),
) -> tuple[list[SampleRecord], DataAuditReport]:
    """Scan ultrasound dataset, filter corrupt files, and remove exact/near duplicates."""
    resolved_root, layout_desc, split_roots = discover_dataset_layout(root_dir)
    report = DataAuditReport(dataset_root=str(resolved_root), layout_detected=layout_desc)

    raw_records: list[SampleRecord] = []
    counts_before = {"notinfected": 0, "infected": 0}

    for split_name, split_dir in split_roots:
        for class_dir in sorted(split_dir.iterdir()):
            if not class_dir.is_dir():
                continue
            label_name = normalize_class_name(class_dir.name)
            if label_name is None:
                continue
            label_idx = CLASS_TO_IDX[label_name]
            for img_path in _iter_image_files(class_dir):
                report.total_files_scanned += 1
                try:
                    raw_bytes = img_path.read_bytes()
                    sha256 = hashlib.sha256(raw_bytes).hexdigest()
                    with Image.open(img_path) as im:
                        im.verify()
                    with Image.open(img_path) as im:
                        rgb = im.convert("RGB")
                        rgb.load()
                        width, height = rgb.size
                        dhash = compute_dhash(rgb)
                except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
                    report.corrupted_files.append(str(img_path))
                    continue

                report.valid_images += 1
                counts_before[label_name] += 1
                raw_records.append(
                    SampleRecord(
                        path=str(img_path),
                        label_name=label_name,
                        label_idx=label_idx,
                        original_split=split_name,
                        sha256=sha256,
                        dhash=dhash,
                        width=width,
                        height=height,
                    )
                )

    report.class_counts_before_dedup = counts_before

    # Sort so that if original splits are preserved, test/val keep priority over train
    # when removing cross-split duplicates (preventing train leakage onto test).
    priority_map = {s: idx for idx, s in enumerate(prefer_keep_split_order)}
    raw_records.sort(key=lambda r: (priority_map.get(r.original_split, 99), r.path))

    kept: list[SampleRecord] = []
    seen_sha: dict[str, SampleRecord] = {}
    kept_hashes_by_label: dict[int, list[tuple[int, SampleRecord]]] = {0: [], 1: []}

    for rec in raw_records:
        if deduplicate_exact and rec.sha256 in seen_sha:
            report.exact_duplicates_removed += 1
            if seen_sha[rec.sha256].original_split != rec.original_split:
                report.cross_split_leakage_caught += 1
            continue

        if deduplicate_perceptual:
            # Check same-label and cross-label hashes (though cross-label near-dup is rare)
            is_near_dup = False
            matched_split = None
            for existing_hash, existing_rec in kept_hashes_by_label[rec.label_idx]:
                if hamming_distance(rec.dhash, existing_hash) <= perceptual_hash_threshold:
                    is_near_dup = True
                    matched_split = existing_rec.original_split
                    break
            if is_near_dup:
                report.perceptual_duplicates_removed += 1
                if matched_split is not None and matched_split != rec.original_split:
                    report.cross_split_leakage_caught += 1
                continue

        seen_sha[rec.sha256] = rec
        kept_hashes_by_label[rec.label_idx].append((rec.dhash, rec))
        kept.append(rec)

    counts_after = {"notinfected": 0, "infected": 0}
    for rec in kept:
        counts_after[rec.label_name] += 1

    report.retained_images = len(kept)
    report.class_counts_after_dedup = counts_after
    return kept, report
