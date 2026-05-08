#!/usr/bin/env python3
"""Download NAVDream packages from KaggleHub."""
from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

FULL_DATASET_HANDLE = "navdreambenchmark/navdream-benchmark"
FULL_DATASET_URL = f"https://www.kaggle.com/datasets/{FULL_DATASET_HANDLE}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download NAVDream with KaggleHub.")
    parser.add_argument(
        "--dataset",
        default=FULL_DATASET_HANDLE,
        help="KaggleHub dataset handle in owner/dataset format.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/navdream"),
        help="Directory where the downloaded package should be copied.",
    )
    parser.add_argument(
        "--no-extract",
        action="store_true",
        help="Copy downloaded files without extracting zip archives.",
    )
    parser.add_argument("--force", action="store_true", help="Force KaggleHub to re-download the package.")
    return parser.parse_args()


def copy_download(download_path: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    for child in download_path.iterdir():
        destination = output_dir / child.name
        if child.is_dir():
            if destination.exists():
                shutil.rmtree(destination)
            shutil.copytree(child, destination)
        else:
            shutil.copy2(child, destination)
    return output_dir


def find_benchmark_dir(output_dir: Path) -> Path | None:
    direct = output_dir / "benchmark"
    if direct.exists():
        return direct

    matches = sorted(path for path in output_dir.rglob("benchmark") if path.is_dir())
    return matches[0] if matches else None


def extract_single_zip(output_dir: Path) -> None:
    if find_benchmark_dir(output_dir) is not None:
        return

    archives = sorted(output_dir.glob("*.zip"))
    if len(archives) != 1:
        return

    with zipfile.ZipFile(archives[0]) as archive:
        archive.extractall(output_dir)


def main() -> None:
    args = parse_args()
    dataset = args.dataset

    try:
        import kagglehub
    except ImportError as exc:
        raise SystemExit("kagglehub is required. Install it with: pip install kagglehub") from exc

    download_path = Path(kagglehub.dataset_download(dataset, force_download=args.force))
    output_dir = copy_download(download_path, args.output_dir)
    if not args.no_extract:
        extract_single_zip(output_dir)

    benchmark_dir = find_benchmark_dir(output_dir)

    print(f"Downloaded NAVDream package to: {output_dir}")
    if benchmark_dir is not None:
        print(f"Set NAVDREAM_BENCHMARK_ROOT={benchmark_dir}")
    else:
        print(f"Warning: benchmark/ was not found. Check the Kaggle dataset layout: {FULL_DATASET_URL}")


if __name__ == "__main__":
    main()
