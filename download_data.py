"""Download a COCO subset and arrange it as YOLO train/test folders.

Run with: uv run download_data.py --images 16
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml
from ultralytics.utils import YAML
from ultralytics.utils.checks import check_yaml
from ultralytics.utils.downloads import safe_download

DATA_DIR = Path("data")
DATASET_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco{images}.zip"

# The available COCO subsets, each with an equal train and val split.
IMAGE_COUNTS = (8, 16, 32, 64)

# All subsets use the standard 80 COCO classes; reuse their names from the Ultralytics config.
COCO_NAMES = YAML.load(check_yaml("coco8.yaml"))["names"]


def arrange_dataset(dataset: Path) -> None:
    """Turn the extracted train and val splits into data/train and data/test."""
    for folder in ("images", "labels"):
        for source, target in (("train", "train"), ("val", "test")):
            (DATA_DIR / target / folder).parent.mkdir(exist_ok=True)
            (dataset / folder / source).rename(DATA_DIR / target / folder)
    (dataset / "LICENSE").rename(DATA_DIR / "LICENSE")
    shutil.rmtree(dataset)


def write_data_yaml() -> None:
    """Write the YOLO dataset config with the COCO class names."""
    config = {
        "path": DATA_DIR.resolve().as_posix(),
        "train": "train/images",
        "val": "test/images",
        "test": "test/images",
        "names": COCO_NAMES,
    }
    (DATA_DIR / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False))


def main() -> None:
    """Download the requested COCO subset once, unless --force is passed."""
    parser = argparse.ArgumentParser(description="Download a COCO subset as YOLO train/test folders.")
    parser.add_argument(
        "--images",
        type=int,
        choices=IMAGE_COUNTS,
        default=8,
        help="total number of images to download (default: %(default)s)",
    )
    parser.add_argument("--force", action="store_true", help="replace existing data/")
    args = parser.parse_args()

    if DATA_DIR.exists() and any(DATA_DIR.iterdir()):
        if not args.force:
            raise SystemExit("data/ already exists. Use --force to download it again.")
        shutil.rmtree(DATA_DIR)
    DATA_DIR.mkdir(exist_ok=True)

    url = DATASET_URL.format(images=args.images)
    dataset = safe_download(url, dir=DATA_DIR, unzip=True, delete=True)
    arrange_dataset(dataset)
    write_data_yaml()

    for split in ("train", "test"):
        images = len(list((DATA_DIR / split / "images").iterdir()))
        print(f"data/{split}: {images} images with labels")
    print("Next: train YOLO with data=data/data.yaml")


if __name__ == "__main__":
    main()
