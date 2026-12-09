"""Train YOLO and print its performance without touching MLflow.

Run with: uv run train.py
"""

from __future__ import annotations

from src.training import print_metrics, train_model


def main() -> None:
    """Train the model and print the train and validation precision."""
    _, metrics = train_model()
    print_metrics(metrics)


if __name__ == "__main__":
    main()
