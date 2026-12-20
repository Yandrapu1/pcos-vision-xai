"""Generate synthetic ovarian ultrasound images matching Kaggle folder layout.

Used for offline smoke-testing, unit tests, and instant Streamlit demos before
downloading the Kaggle dataset.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def synthesize_ultrasound_scan(
    infected: bool,
    rng: np.random.Generator,
    size: int = 224,
) -> np.ndarray:
    """Create a realistic grayscale-like RGB ultrasound image with speckle & follicles."""
    # Dark ultrasound sector fan background
    yy, xx = np.mgrid[0:size, 0:size]
    cx, cy = size // 2, int(size * 0.10)
    dx = xx - cx
    dy = yy - cy
    dist = np.sqrt(dx**2 + dy**2)
    angle = np.abs(np.arctan2(dx, np.maximum(dy, 1.0)))

    sector_mask = (dist < size * 0.92) & (dist > size * 0.08) & (angle < 0.72)

    img = np.zeros((size, size), dtype=np.float32) + 8.0
    # Base tissue echogenicity inside fan
    tissue = 55.0 + 18.0 * np.exp(-((dist - size * 0.52) ** 2) / (2.0 * (size * 0.25) ** 2))
    img = np.where(sector_mask, tissue, img)

    # Ovarian boundary ellipse
    ov_cx = int(size * (0.5 + rng.uniform(-0.06, 0.06)))
    ov_cy = int(size * (0.56 + rng.uniform(-0.05, 0.05)))
    rx = int(size * rng.uniform(0.22, 0.27))
    ry = int(size * rng.uniform(0.16, 0.21))

    ov_dist = ((xx - ov_cx) / rx) ** 2 + ((yy - ov_cy) / ry) ** 2
    ovary_mask = ov_dist <= 1.0
    stroma_val = 96.0 if infected else 76.0
    img = np.where(ovary_mask & sector_mask, stroma_val, img)

    if infected:
        # Classic PCOS "string-of-pearls": 10-16 small peripheral dark cysts
        n_follicles = int(rng.integers(10, 17))
        base_theta = rng.uniform(0, 2 * math.pi)
        for i in range(n_follicles):
            theta = base_theta + (2 * math.pi * i / n_follicles) + rng.uniform(-0.12, 0.12)
            radial = rng.uniform(0.60, 0.80)
            fx = int(ov_cx + radial * rx * math.cos(theta))
            fy = int(ov_cy + radial * ry * math.sin(theta))
            fr = int(rng.integers(max(4, size // 36), max(7, size // 24)))
            cv2.circle(img, (fx, fy), fr, color=18.0, thickness=-1)
            cv2.circle(img, (fx, fy), fr + 1, color=112.0, thickness=1)
    else:
        # Healthy ovary: 1-3 normal scattered follicles
        n_follicles = int(rng.integers(1, 4))
        for _ in range(n_follicles):
            fx = int(ov_cx + rng.uniform(-0.45, 0.45) * rx)
            fy = int(ov_cy + rng.uniform(-0.45, 0.45) * ry)
            fr = int(rng.integers(max(6, size // 28), max(11, size // 18)))
            cv2.circle(img, (fx, fy), fr, color=20.0, thickness=-1)

    # Multiplicative ultrasound speckle noise
    speckle = rng.normal(loc=1.0, scale=0.14, size=(size, size)).astype(np.float32)
    img = img * np.where(sector_mask, speckle, 1.0)
    img = cv2.GaussianBlur(img, (3, 3), sigmaX=0.6)
    uint8_gray = np.clip(img, 0, 255).astype(np.uint8)
    return cv2.cvtColor(uint8_gray, cv2.COLOR_GRAY2RGB)


def generate_demo_dataset(
    out_dir: Path,
    train_per_class: int = 36,
    test_per_class: int = 12,
    size: int = 224,
    seed: int = 42,
) -> Path:
    rng = np.random.default_rng(seed)
    splits = {"train": train_per_class, "test": test_per_class}
    for split, count in splits.items():
        for label_name, infected in (("infected", True), ("notinfected", False)):
            folder = out_dir / split / label_name
            folder.mkdir(parents=True, exist_ok=True)
            for idx in range(count):
                rgb = synthesize_ultrasound_scan(infected=infected, rng=rng, size=size)
                Image.fromarray(rgb).save(folder / f"{label_name}_{idx:03d}.png")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic PCOS ultrasound dataset for smoke-testing.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/demo"), help="Output dataset root directory.")
    parser.add_argument("--train-per-class", type=int, default=36)
    parser.add_argument("--test-per-class", type=int, default=12)
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = generate_demo_dataset(
        out_dir=args.out_dir,
        train_per_class=args.train_per_class,
        test_per_class=args.test_per_class,
        size=args.size,
        seed=args.seed,
    )
    total = 2 * (args.train_per_class + args.test_per_class)
    print(f"Generated {total} synthetic ultrasound images under: {out}")


if __name__ == "__main__":
    main()
