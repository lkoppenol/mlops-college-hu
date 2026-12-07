"""Train YOLO and print its performance without touching MLflow.

Run with: uv run train.py
"""

from __future__ import annotations

from src.training import print_metrics, train_model


def main() -> None:
    """Train the model and print the train, validation, and test metrics."""
    save_dir, metrics = train_model()
    print(f"Training outputs: {save_dir}")
    print_metrics(metrics)


if __name__ == "__main__":
    main()
