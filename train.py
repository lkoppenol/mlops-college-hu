"""Fine-tune YOLO on the downloaded dataset and track the run in MLflow.

Run with: uv run train.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import mlflow
from ultralytics import YOLO, settings

from src.yolo_model import YoloModel

EXPERIMENT_NAME = "yolo-training"
DATA_YAML = "data/data.yaml"
MODELS_DIR = Path("models")
BASE_MODEL = "yolo11n.pt"
MODEL_ARTIFACT_NAME = "model"
MODEL_NAME = "yolo-detector"
EPOCHS = 1
IMAGE_SIZE = 320
BATCH_SIZE = 4


def ensure_dataset() -> None:
    """Stop early with a helpful message when the dataset is missing."""
    if not Path(DATA_YAML).exists():
        raise SystemExit(f"{DATA_YAML} not found. Run `uv run download_data.py` first.")


def log_training_metrics(metrics: dict[str, float], save_dir: Path) -> None:
    """Log the final train losses and validation metrics from a run."""
    with (save_dir / "results.csv").open(newline="") as results_file:
        last_epoch = list(csv.DictReader(results_file))[-1]
    mlflow.log_metrics(
        {
            "train/box_loss": float(last_epoch["train/box_loss"]),
            "train/cls_loss": float(last_epoch["train/cls_loss"]),
            "train/dfl_loss": float(last_epoch["train/dfl_loss"]),
            "val/precision": float(metrics["metrics/precision(B)"]),
            "val/recall": float(metrics["metrics/recall(B)"]),
            "val/mAP50": float(metrics["metrics/mAP50(B)"]),
            "val/mAP50-95": float(metrics["metrics/mAP50-95(B)"]),
        }
    )


def log_test_metrics(model: YOLO, save_dir: Path) -> None:
    """Evaluate on the test split and log the results as separate metrics."""
    results = model.val(
        data=DATA_YAML,
        split="test",
        imgsz=IMAGE_SIZE,
        save_dir=str(save_dir / "test"),
        verbose=False,
    )
    metrics = results.results_dict
    mlflow.log_metrics(
        {
            "test/precision": float(metrics["metrics/precision(B)"]),
            "test/recall": float(metrics["metrics/recall(B)"]),
            "test/mAP50": float(metrics["metrics/mAP50(B)"]),
            "test/mAP50-95": float(metrics["metrics/mAP50-95(B)"]),
        }
    )


def train() -> str:
    """Fine-tune YOLO, log train/test results to MLflow, and return the run id."""
    ensure_dataset()
    MODELS_DIR.mkdir(exist_ok=True)
    model = YOLO(str(MODELS_DIR / BASE_MODEL))

    # One experiment groups all training attempts; each run is one attempt.
    mlflow.set_experiment(EXPERIMENT_NAME)

    # Ultralytics 8.4 enables its own MLflow logging when mlflow is installed.
    # Disable it so the explicit calls in this script are the only logs.
    original_mlflow_setting = settings["mlflow"]
    settings.update({"mlflow": False})
    try:
        with mlflow.start_run() as run:
            save_dir = Path("runs") / run.info.run_id
            mlflow.log_params(
                {
                    "base_model": BASE_MODEL,
                    "data": DATA_YAML,
                    "epochs": EPOCHS,
                    "imgsz": IMAGE_SIZE,
                    "batch": BATCH_SIZE,
                }
            )

            model.train(
                data=DATA_YAML,
                epochs=EPOCHS,
                imgsz=IMAGE_SIZE,
                batch=BATCH_SIZE,
                # Keep outputs in this repository instead of Ultralytics' global
                # runs_dir setting, which would otherwise swallow a relative project.
                save_dir=str(save_dir),
            )

            log_training_metrics(model.trainer.metrics, save_dir)
            log_test_metrics(model, save_dir)

            # Save the best weights as an MLflow model, then register it so later
            # steps can load a versioned model by name.
            logged_model = mlflow.pyfunc.log_model(
                name=MODEL_ARTIFACT_NAME,
                python_model=YoloModel(),
                artifacts={"weights": str(save_dir / "weights" / "best.pt")},
                code_paths=["src"],
                pip_requirements=["ultralytics"],
            )
            model_version = mlflow.register_model(
                model_uri=logged_model.model_uri,
                name=MODEL_NAME,
            )

            # The run's artifacts include results.csv, plots, and model weights.
            mlflow.log_artifacts(save_dir, artifact_path="training")
            print(f"MLflow run id: {run.info.run_id}")
            print(f"Registered model: models:/{MODEL_NAME}/{model_version.version}")
            print("Open the results with: uv run mlflow ui --port 5000")
            return run.info.run_id
    finally:
        settings.update({"mlflow": original_mlflow_setting})


if __name__ == "__main__":
    train()
