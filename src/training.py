"""Train a YOLO model and evaluate it on the test split."""

from __future__ import annotations

import csv
from pathlib import Path
from uuid import uuid4

from ultralytics import YOLO, settings

DATA_YAML = "data/data.yaml"
MODELS_DIR = Path("models")
BASE_MODEL = "yolo11n.pt"
EPOCHS = 1
IMAGE_SIZE = 320
BATCH_SIZE = 4


def ensure_dataset() -> None:
    """Stop early with a helpful message when the dataset is missing."""
    if not Path(DATA_YAML).exists():
        raise SystemExit(f"{DATA_YAML} not found. Run `uv run download_data.py` first.")


def train_model(name: str | None = None) -> tuple[Path, dict[str, float]]:
    """Train on the training split, evaluate on test, and return the output dir and metrics."""
    ensure_dataset()
    MODELS_DIR.mkdir(exist_ok=True)
    model = YOLO(str(MODELS_DIR / BASE_MODEL))
    save_dir = Path("runs") / (name or uuid4().hex)

    # Ultralytics 8.4 enables its own MLflow logging when mlflow is installed.
    # Disable it during training so the scripts control what is logged.
    original_mlflow_setting = settings["mlflow"]
    settings.update({"mlflow": False})
    try:
        model.train(
            data=DATA_YAML,
            epochs=EPOCHS,
            imgsz=IMAGE_SIZE,
            batch=BATCH_SIZE,
            # Keep outputs in this repository instead of Ultralytics' global runs_dir.
            save_dir=str(save_dir),
        )
    finally:
        settings.update({"mlflow": original_mlflow_setting})

    metrics = training_metrics(model.trainer.metrics, save_dir)
    metrics.update(test_metrics(model, save_dir))
    return save_dir, metrics


def training_metrics(metrics: dict[str, float], save_dir: Path) -> dict[str, float]:
    """Return the final train losses and validation metrics."""
    with (save_dir / "results.csv").open(newline="") as results_file:
        last_epoch = list(csv.DictReader(results_file))[-1]
    return {
        "train/box_loss": float(last_epoch["train/box_loss"]),
        "train/cls_loss": float(last_epoch["train/cls_loss"]),
        "train/dfl_loss": float(last_epoch["train/dfl_loss"]),
        "val/precision": float(metrics["metrics/precision(B)"]),
        "val/recall": float(metrics["metrics/recall(B)"]),
        "val/mAP50": float(metrics["metrics/mAP50(B)"]),
        "val/mAP50-95": float(metrics["metrics/mAP50-95(B)"]),
    }


def test_metrics(model: YOLO, save_dir: Path) -> dict[str, float]:
    """Evaluate the model on the test split and return the metrics."""
    results = model.val(
        data=DATA_YAML,
        split="test",
        imgsz=IMAGE_SIZE,
        save_dir=str(save_dir / "test"),
        verbose=False,
    )
    metrics = results.results_dict
    return {
        "test/precision": float(metrics["metrics/precision(B)"]),
        "test/recall": float(metrics["metrics/recall(B)"]),
        "test/mAP50": float(metrics["metrics/mAP50(B)"]),
        "test/mAP50-95": float(metrics["metrics/mAP50-95(B)"]),
    }


def print_metrics(metrics: dict[str, float]) -> None:
    """Print each metric on its own line."""
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")
