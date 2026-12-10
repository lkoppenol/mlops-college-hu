"""Train YOLO, log the run to MLflow, and register the model.

Run with: uv run train_and_save.py
"""

from __future__ import annotations

from pathlib import Path

import mlflow
from mlflow.data.meta_dataset import MetaDataset
from mlflow.data.sources import LocalArtifactDatasetSource

from src.training import (
    BASE_MODEL,
    BATCH_SIZE,
    DATA_YAML,
    EPOCHS,
    IMAGE_SIZE,
    train_model,
)
from src.yolo_model import YoloModel

# Assignment 1: An MLflow experiment groups related runs. Rename this
# experiment to something of your own, for example "yolo-training-yourname",
# then run the script again and find your experiment in the MLflow UI. Your old
# runs stay in the old experiment, so you can compare both.
EXPERIMENT_NAME = "yolo-training"
MODEL_ARTIFACT_NAME = "model"
MODEL_NAME = "yolo-detector"
DATA_DIR = Path("data")
DATASET_NAME = "coco-training-data"


def log_training_dataset() -> None:
    """Log the downloaded dataset files as the current run's training dataset."""
    # A dataset input records where the training data came from, without
    # copying the image and label files into the artifact store.
    source = LocalArtifactDatasetSource(DATA_DIR.resolve().as_posix())
    dataset = MetaDataset(source, name=DATASET_NAME)
    mlflow.log_input(dataset, context="training")


def train_and_save() -> str:
    """Train YOLO, log the learning rate and precision, register the model, and return the run id."""
    # One experiment groups all training attempts; each run is one attempt.
    mlflow.set_experiment(EXPERIMENT_NAME)
    # Assignment 3b: Experiment tags describe the whole experiment, not a single
    # run. This tag marks that every run samples a random learning rate. Change
    # the tag to describe your experiment, or remove it, and inspect the
    # experiment page in the MLflow UI.
    mlflow.set_experiment_tag("randomized learning_rate", "true")

    with mlflow.start_run() as run:
        log_training_dataset()
        save_dir, learning_rate, metrics = train_model(run.info.run_id)
        mlflow.log_params(
            {
                "base_model": BASE_MODEL,
                "data": DATA_YAML,
                "epochs": EPOCHS,
                "imgsz": IMAGE_SIZE,
                "batch": BATCH_SIZE,
                "lr0": learning_rate,
            }
        )
        mlflow.log_metrics(metrics)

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


if __name__ == "__main__":
    train_and_save()
