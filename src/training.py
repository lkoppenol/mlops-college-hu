"""Train a YOLO model and report train and validation precision."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from io import StringIO
from math import log10
from pathlib import Path
from random import uniform
from uuid import uuid4

from ultralytics import YOLO, settings
from ultralytics.utils import LOGGER

DATA_YAML = "data/data.yaml"
MODELS_DIR = Path("models")
BASE_MODEL = "yolo11n.pt"
EPOCHS = 1
IMAGE_SIZE = 320
BATCH_SIZE = 4
LEARNING_RATE_MIN = 1e-4
LEARNING_RATE_MAX = 1e-1


@contextmanager
def quiet() -> Iterator[None]:
    """Hide Ultralytics progress bars and log tables."""
    was_disabled = LOGGER.disabled
    LOGGER.disabled = True
    try:
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            yield
    finally:
        LOGGER.disabled = was_disabled


def random_learning_rate() -> float:
    """Draw a learning rate on a log scale so each order of magnitude is equally likely."""
    exponent = uniform(log10(LEARNING_RATE_MIN), log10(LEARNING_RATE_MAX))
    return 10.0**exponent


def ensure_dataset() -> None:
    """Stop early with a helpful message when the dataset is missing."""
    if not Path(DATA_YAML).exists():
        raise SystemExit(f"{DATA_YAML} not found. Run `uv run download_data.py` first.")


def train_model(name: str | None = None) -> tuple[Path, float, dict[str, float]]:
    """Train on the training split and return the output dir, learning rate, and precision."""
    ensure_dataset()
    MODELS_DIR.mkdir(exist_ok=True)
    model = YOLO(str(MODELS_DIR / BASE_MODEL))
    save_dir = Path("runs") / (name or uuid4().hex)

    # Assignment 3a: Every run samples a random learning rate. Change it (use a
    # fixed value or narrow the range) so the model scores better than the
    # random runs. Run the script a few times and compare the metrics in the
    # MLflow UI to see the effect.
    learning_rate = random_learning_rate()

    # Ultralytics 8.4 enables its own MLflow logging when mlflow is installed.
    # Disable it during training so the scripts control what is logged.
    original_mlflow_setting = settings["mlflow"]
    settings.update({"mlflow": False})
    try:
        print("Training model")
        print(f"lr0: {learning_rate:.6f}")
        with quiet():
            model.train(
                data=DATA_YAML,
                epochs=EPOCHS,
                imgsz=IMAGE_SIZE,
                batch=BATCH_SIZE,
                lr0=learning_rate,
                # Ultralytics' default optimizer="auto" ignores lr0 on small runs,
                # so choose SGD explicitly to make the sampled learning rate matter.
                optimizer="SGD",
                # Keep outputs in this repository instead of Ultralytics' global runs_dir.
                save_dir=str(save_dir),
                verbose=False,
            )
        print("Evaluating model")
        with quiet():
            results = model.val(
                data=DATA_YAML,
                split="train",
                imgsz=IMAGE_SIZE,
                save_dir=str(save_dir / "train"),
                verbose=False,
            )
    finally:
        settings.update({"mlflow": original_mlflow_setting})

    # Assignment 2: These metrics report precision. Change them to report recall
    # instead: update the dictionary keys and the results_dict lookups, then
    # rerun the training and check the new metric names in MLflow. The possible
    # metric keys are listed in the DetMetrics.results_dict reference:
    # https://docs.ultralytics.com/reference/utils/metrics/#ultralytics.utils.metrics.DetMetrics.results_dict
    metrics = {
        "train/precision": float(results.results_dict["metrics/precision(B)"]),
        "val/precision": float(model.trainer.metrics["metrics/precision(B)"]),
    }
    return save_dir, learning_rate, metrics


def print_metrics(metrics: dict[str, float]) -> None:
    """Print each metric on its own line."""
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")
