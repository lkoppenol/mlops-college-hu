"""Download COCO8 and arrange it as YOLO train/test folders.

Run with: uv run download_data.py
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

DATA_DIR = Path("data")
DATASET_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8.zip"

# The 80 COCO class names, in the order used by the label files.
COCO_NAMES = (
    "person|bicycle|car|motorcycle|airplane|bus|train|truck|boat|traffic light|"
    "fire hydrant|stop sign|parking meter|bench|bird|cat|dog|horse|sheep|cow|"
    "elephant|bear|zebra|giraffe|backpack|umbrella|handbag|tie|suitcase|frisbee|"
    "skis|snowboard|sports ball|kite|baseball bat|baseball glove|skateboard|surfboard|"
    "tennis racket|bottle|wine glass|cup|fork|knife|spoon|bowl|banana|apple|sandwich|orange|"
    "broccoli|carrot|hot dog|pizza|donut|cake|chair|couch|potted plant|bed|"
    "dining table|toilet|tv|laptop|mouse|remote|keyboard|cell phone|microwave|oven|"
    "toaster|sink|refrigerator|book|clock|vase|scissors|teddy bear|hair drier|toothbrush"
).split("|")


def download(url: str, destination: Path) -> None:
    """Download the dataset archive and report its size."""
    print(f"Downloading {url}")
    with urllib.request.urlopen(url, timeout=60) as response:
        with destination.open("wb") as archive:
            shutil.copyfileobj(response, archive)
    print(f"Downloaded {destination.name} ({destination.stat().st_size / 1024:.0f} KB)")


def prepare_dataset(archive: Path, workspace: Path) -> None:
    """Extract the archive and copy its splits into data/train and data/test."""
    with zipfile.ZipFile(archive) as zip_file:
        zip_file.extractall(workspace)
    source = workspace / "coco8"
    # COCO8 ships train and val splits; the val split becomes our test set.
    for source_split, target_split in (("train", "train"), ("val", "test")):
        target = DATA_DIR / target_split
        shutil.copytree(source / "images" / source_split, target / "images")
        shutil.copytree(source / "labels" / source_split, target / "labels")
    shutil.copy(source / "LICENSE", DATA_DIR / "LICENSE")


def write_data_yaml() -> None:
    """Write the YOLO dataset config with the COCO class names."""
    names = "\n".join(f"  {index}: {name}" for index, name in enumerate(COCO_NAMES))
    config = (
        f"path: {DATA_DIR.resolve().as_posix()}\n"
        "train: train/images\n"
        "val: test/images\n"
        "test: test/images\n"
        "names:\n"
        f"{names}\n"
    )
    (DATA_DIR / "data.yaml").write_text(config)


def validate_split(split: str) -> int:
    """Check that images and YOLO labels match, then return the image count."""
    split_dir = DATA_DIR / split
    images = sorted((split_dir / "images").iterdir())
    labels = sorted((split_dir / "labels").glob("*.txt"))
    if len(images) != len(labels):
        raise SystemExit(f"{split}: {len(images)} images but {len(labels)} labels")
    for image in images:
        label = split_dir / "labels" / f"{image.stem}.txt"
        if not label.exists():
            raise SystemExit(f"{split}: missing label file for {image.name}")
        for line in label.read_text().splitlines():
            fields = line.split()
            if len(fields) != 5 or not 0 <= int(fields[0]) < len(COCO_NAMES):
                raise SystemExit(f"{split}: invalid label line in {label.name}: {line}")
    return len(images)


def main() -> None:
    """Download the dataset once, unless --force is passed."""
    parser = argparse.ArgumentParser(description="Download COCO8 as YOLO train/test folders.")
    parser.add_argument("--force", action="store_true", help="replace existing data/")
    args = parser.parse_args()

    if DATA_DIR.exists() and any(DATA_DIR.iterdir()):
        if not args.force:
            raise SystemExit("data/ already exists. Use --force to download it again.")
        shutil.rmtree(DATA_DIR)
    DATA_DIR.mkdir(parents=True)

    with tempfile.TemporaryDirectory() as workspace:
        archive = Path(workspace) / "coco8.zip"
        download(DATASET_URL, archive)
        prepare_dataset(archive, Path(workspace))

    write_data_yaml()
    train_images = validate_split("train")
    test_images = validate_split("test")
    print(f"data/train: {train_images} images with labels")
    print(f"data/test: {test_images} images with labels")
    print("Next: train YOLO with data=data/data.yaml")


if __name__ == "__main__":
    main()
