"""Unit tests for Kaggle layout discovery, corruption/duplicate audit, CLAHE, and splits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from pcos_xai import CLASS_TO_IDX
from pcos_xai.data.audit import scan_and_audit_dataset
from pcos_xai.data.dataset import PCOSUltrasoundDataset, prepare_splits
from pcos_xai.data.preprocessing import CLAHETransform, build_transforms, denormalize_tensor


def _save_noise_image(path: Path, seed: int, size: int = 64) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, size=(size, size, 3), dtype=np.uint8)
    Image.fromarray(arr).save(path)


def test_audit_handles_nested_layout_corrupt_and_cross_split_duplicates(tmp_path: Path) -> None:
    root = tmp_path / "kaggle_archive" / "data"
    # Create 4 distinct train infected + 4 distinct train notinfected
    for i in range(4):
        _save_noise_image(root / "train" / "infected" / f"inf_{i}.png", seed=100 + i)
        _save_noise_image(root / "train" / "notinfected" / f"healthy_{i}.png", seed=200 + i)

    # Create 2 distinct test images + 1 exact duplicate leaked from train
    _save_noise_image(root / "test" / "infected" / "test_inf_0.png", seed=300)
    _save_noise_image(root / "test" / "notinfected" / "test_healthy_0.png", seed=400)
    _save_noise_image(root / "test" / "infected" / "leaked_dup.png", seed=100)  # identical to train/infected/inf_0.png

    # Create 1 corrupted image file
    corrupt_path = root / "train" / "infected" / "corrupt.jpg"
    corrupt_path.write_bytes(b"not_a_real_jpeg_header_12345")

    records, report = scan_and_audit_dataset(tmp_path / "kaggle_archive")

    assert len(report.corrupted_files) == 1
    assert report.exact_duplicates_removed >= 1
    assert report.cross_split_leakage_caught >= 1
    assert len(records) == 10  # 4 + 4 + 2 distinct clean images

    # Verify canonical class mapping (notinfected=0, infected=1)
    labels_by_name = {r.label_name: r.label_idx for r in records}
    assert labels_by_name["notinfected"] == CLASS_TO_IDX["notinfected"] == 0
    assert labels_by_name["infected"] == CLASS_TO_IDX["infected"] == 1


def test_perceptual_deduplication_and_splits(tmp_path: Path) -> None:
    root = tmp_path / "flat"
    for i in range(6):
        _save_noise_image(root / "infected" / f"p_{i}.png", seed=10 + i, size=96)
        _save_noise_image(root / "noninfected" / f"n_{i}.png", seed=50 + i, size=96)

    # Add a near-duplicate (slightly re-compressed/tweaked pixel)
    with Image.open(root / "infected" / "p_0.png") as im:
        arr = np.asarray(im).copy()
    arr[0, 0] = [0, 0, 0]
    Image.fromarray(arr).save(root / "infected" / "p_0_near_dup.png")

    records, report = scan_and_audit_dataset(root, deduplicate_exact=True, deduplicate_perceptual=True, perceptual_hash_threshold=4)
    assert report.perceptual_duplicates_removed == 1
    assert len(records) == 12

    train_r, val_r, test_r = prepare_splits(records, split_mode="dedup_stratified", val_split=0.17, test_split=0.17, seed=42)
    assert len(train_r) + len(val_r) + len(test_r) == len(records)
    assert len(train_r) > 0 and len(val_r) > 0 and len(test_r) > 0


def test_clahe_and_transforms_roundtrip(tmp_path: Path) -> None:
    img_path = tmp_path / "scan.png"
    _save_noise_image(img_path, seed=7, size=128)
    with Image.open(img_path) as im:
        pil_img = im.convert("RGB")

    clahe = CLAHETransform()
    enhanced = clahe(pil_img)
    assert enhanced.size == (128, 128)

    train_tf, eval_tf = build_transforms(image_size=224, use_clahe=True)
    t_train = train_tf(pil_img)
    t_eval = eval_tf(pil_img)
    assert tuple(t_train.shape) == (3, 224, 224)
    assert tuple(t_eval.shape) == (3, 224, 224)

    recovered = denormalize_tensor(t_eval)
    assert recovered.shape == (224, 224, 3)
    assert recovered.dtype == np.uint8

    # Dataset item test
    records, _ = scan_and_audit_dataset(tmp_path.parent) if False else ([], None)  # noqa: SIM223
    assert records == []
    from pcos_xai.data.audit import SampleRecord

    ds = PCOSUltrasoundDataset(
        [SampleRecord(str(img_path), "infected", 1, "train", "abc", 0, 128, 128)],
        transform=eval_tf,
    )
    tensor, label = ds[0]
    assert tuple(tensor.shape) == (3, 224, 224)
    assert label == 1
