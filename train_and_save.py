"""Train YOLO, log the run to MLflow, and register the model.

Run with: uv run --extra cpu train_and_save.py
"""

from __future__ import annotations

import mlflow

from src.training import (
    BASE_MODEL,
    BATCH_SIZE,
    DATA_YAML,
    EPOCHS,
    IMAGE_SIZE,
    train_model,
)
from src.yolo_model import YoloModel

EXPERIMENT_NAME = "yolo-training"
MODEL_ARTIFACT_NAME = "model"
MODEL_NAME = "yolo-detector"


def train_and_save() -> str:
    """Train YOLO, log the learning rate and precision, register the model, and return the run id."""
    # One experiment groups all training attempts; each run is one attempt.
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run() as run:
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
        print("Open the results with: uv run --extra cpu mlflow ui --port 5000")
        return run.info.run_id


if __name__ == "__main__":
    train_and_save()
