"""Download a COCO subset and arrange it as YOLO train/test folders.

Run with: uv run --extra cpu download_data.py --images 16
"""

from __future__ import annotations

import argparse
import shutil
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import yaml
from ultralytics.utils import YAML
from ultralytics.utils.checks import check_yaml
from ultralytics.utils.downloads import safe_download

DATA_DIR = Path("data")
DATASET_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco{images}.zip"
LABELS_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip"
VAL_IMAGE_URL = "http://images.cocodataset.org/val2017"

# Small presets ship with an equal train and val split. Larger custom counts are
# built from the labeled val2017 images instead of downloading the full COCO set.
PRESET_IMAGES = (8, 16, 32, 64)
CUSTOM_MIN = 100
MAX_IMAGES = 4952  # Labeled val2017 images; 48 of the 5000 val2017 images have no annotations.

# All subsets use the standard 80 COCO classes; reuse their names from the Ultralytics config.
COCO_NAMES = YAML.load(check_yaml("coco8.yaml"))["names"]


def image_count(value: str) -> int:
    """Parse --images into a preset size or a custom COCO val2017 subset size."""
    try:
        count = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not a number") from None
    if count in PRESET_IMAGES or CUSTOM_MIN <= count <= MAX_IMAGES:
        return count
    presets = ", ".join(str(size) for size in PRESET_IMAGES)
    raise argparse.ArgumentTypeError(f"choose {presets}, or {CUSTOM_MIN}-{MAX_IMAGES}")


def arrange_preset(dataset: Path) -> None:
    """Turn an extracted preset's train and val splits into data/train and data/test."""
    for folder in ("images", "labels"):
        for source, target in (("train", "train"), ("val", "test")):
            (DATA_DIR / target / folder).parent.mkdir(exist_ok=True)
            (dataset / folder / source).rename(DATA_DIR / target / folder)
    (dataset / "LICENSE").rename(DATA_DIR / "LICENSE")
    shutil.rmtree(dataset)


def prepare_val_subset(count: int) -> None:
    """Download COCO2017 labels and only the val2017 images needed for a custom subset."""
    extracted = safe_download(LABELS_URL, dir=DATA_DIR, unzip=True, delete=True)
    labels_src = extracted / "labels" / "val2017"
    available = sorted(path.stem for path in labels_src.glob("*.txt"))
    if count > len(available):
        raise SystemExit(f"Only {len(available)} labeled val2017 images are available.")
    stems = available[:count]
    # Hold out every fourth image for the test split, about 25% of the subset.
    test_stems = set(stems[::4])

    for split, selected in (
        ("train", [stem for stem in stems if stem not in test_stems]),
        ("test", [stem for stem in stems if stem in test_stems]),
    ):
        labels_dst = DATA_DIR / split / "labels"
        labels_dst.mkdir(parents=True)
        for stem in selected:
            shutil.copy(labels_src / f"{stem}.txt", labels_dst / f"{stem}.txt")
        urls = [f"{VAL_IMAGE_URL}/{stem}.jpg" for stem in selected]
        print(f"Downloading {len(urls)} {split} images...")
        fetch = partial(safe_download, dir=DATA_DIR / split / "images", progress=False)
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(fetch, urls))

    (extracted / "LICENSE").rename(DATA_DIR / "LICENSE")
    shutil.rmtree(extracted)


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
        type=image_count,
        default=8,
        help=f"total images: 8, 16, 32, 64, or {CUSTOM_MIN}-{MAX_IMAGES} (default: %(default)s)",
    )
    parser.add_argument("--force", action="store_true", help="replace existing data/")
    args = parser.parse_args()

    if DATA_DIR.exists() and any(DATA_DIR.iterdir()):
        if not args.force:
            raise SystemExit("data/ already exists. Use --force to download it again.")
        shutil.rmtree(DATA_DIR)
    DATA_DIR.mkdir(exist_ok=True)

    if args.images in PRESET_IMAGES:
        url = DATASET_URL.format(images=args.images)
        dataset = safe_download(url, dir=DATA_DIR, unzip=True, delete=True)
        arrange_preset(dataset)
    else:
        prepare_val_subset(args.images)
    write_data_yaml()

    for split in ("train", "test"):
        images = len(list((DATA_DIR / split / "images").iterdir()))
        print(f"data/{split}: {images} images with labels")
    print("Next: train YOLO with data=data/data.yaml")


if __name__ == "__main__":
    main()
