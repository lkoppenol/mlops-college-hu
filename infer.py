"""Run inference with the champion model on one image.

Run with: uv run --extra cpu infer.py data/train/images/000000000009.jpg
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mlflow.pyfunc

from check_champion import champion_exists

MODEL_URI = "models:/yolo-detector@champion"
DEFAULT_IMAGE = "data/train/images/000000000009.jpg"


def parse_args() -> argparse.Namespace:
    """Return the image path from the command line."""
    parser = argparse.ArgumentParser(description="Run YOLO inference with the champion model.")
    parser.add_argument("image", nargs="?", default=DEFAULT_IMAGE, help="path to an image")
    return parser.parse_args()


def main() -> None:
    """Load the champion model, run inference on the image, and print the detections."""
    args = parse_args()
    if not Path(args.image).exists():
        raise SystemExit(f"Image not found: {args.image}")
    if not champion_exists():
        raise SystemExit("No champion, not ready for deployment. See README step 6.")

    model = mlflow.pyfunc.load_model(MODEL_URI)
    detections = model.predict([args.image])[0]

    print(f"Image: {args.image}")
    for detection in detections:
        box = ", ".join(f"{value:.1f}" for value in detection["box_xyxy"])
        print(f"{detection['class']}: {detection['confidence']:.2f} [{box}]")
    if not detections:
        print("No detections")


if __name__ == "__main__":
    main()
