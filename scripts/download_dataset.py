"""Download and audit the Kaggle PCOS ultrasound dataset.

Dataset: https://www.kaggle.com/datasets/anaghachoudhari/pcos-detection-using-ultrasound-images
"""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

from pcos_xai.data.audit import scan_and_audit_dataset

KAGGLE_SLUG = "anaghachoudhari/pcos-detection-using-ultrasound-images"


def copy_or_extract_source(source: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    if source.is_file() and source.suffix.lower() == ".zip":
        print(f"Extracting {source} -> {dest_dir} ...")
        with zipfile.ZipFile(source, "r") as zf:
            zf.extractall(dest_dir)
    elif source.is_dir():
        print(f"Syncing local dataset {source} -> {dest_dir} ...")
        for item in source.iterdir():
            target = dest_dir / item.name
            if item.is_dir():
                shutil.copytree(item, target, dirs_exist_ok=True)
            else:
                shutil.copy2(item, target)
    else:
        raise ValueError(f"Unsupported source path: {source}")


def download_via_kagglehub(dest_dir: Path) -> Path:
    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError("kagglehub is not installed. Run `pip install kagglehub`.") from exc

    print(f"Downloading Kaggle dataset '{KAGGLE_SLUG}' via kagglehub...")
    cached_path = Path(kagglehub.dataset_download(KAGGLE_SLUG))
    print(f"KaggleHub cache location: {cached_path}")
    copy_or_extract_source(cached_path, dest_dir)
    return dest_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Download/register and audit the Kaggle PCOS ultrasound dataset.")
    parser.add_argument("--dest", type=Path, default=Path("data/raw"), help="Destination dataset directory.")
    parser.add_argument(
        "--local-source",
        type=Path,
        default=None,
        help="Optional local Kaggle zip file or already-extracted folder instead of downloading.",
    )
    parser.add_argument("--audit-only", action="store_true", help="Only audit an existing directory at --dest.")
    args = parser.parse_args()

    if not args.audit_only:
        if args.local_source is not None:
            copy_or_extract_source(args.local_source, args.dest)
        else:
            try:
                download_via_kagglehub(args.dest)
            except Exception as exc:
                print(
                    f"\n[ERROR] Automatic Kaggle download failed: {exc}\n"
                    "If Kaggle requires authentication, either:\n"
                    "  1. Set KAGGLE_USERNAME & KAGGLE_KEY (or place ~/.kaggle/kaggle.json), OR\n"
                    "  2. Download the archive from:\n"
                    f"     https://www.kaggle.com/datasets/{KAGGLE_SLUG}\n"
                    "     and pass: python scripts/download_dataset.py --local-source path/to/archive.zip\n"
                )
                raise SystemExit(1) from exc

    print(f"\nRunning integrity & leak-free deduplication audit on {args.dest} ...")
    records, report = scan_and_audit_dataset(args.dest)
    report_path = args.dest / "audit_report.json"
    report.save(report_path)

    print("=== Dataset Audit Summary ===")
    print(f"Resolved root              : {report.dataset_root}")
    print(f"Detected layout            : {report.layout_detected}")
    print(f"Total image files scanned  : {report.total_files_scanned}")
    print(f"Valid readable images      : {report.valid_images}")
    print(f"Corrupted files skipped    : {len(report.corrupted_files)}")
    print(f"Exact duplicates removed   : {report.exact_duplicates_removed}")
    print(f"Perceptual dups removed    : {report.perceptual_duplicates_removed}")
    print(f"Cross-split leakage caught : {report.cross_split_leakage_caught}")
    print(f"Clean retained images      : {len(records)}")
    print(f"Class counts (before dedup): {report.class_counts_before_dedup}")
    print(f"Class counts (after dedup) : {report.class_counts_after_dedup}")
    print(f"Audit report saved to      : {report_path}")


if __name__ == "__main__":
    main()
