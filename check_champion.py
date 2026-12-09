"""Check whether the registered model is aliased as champion.

Run with: uv run --extra cpu check_champion.py
"""

from __future__ import annotations

from mlflow import MlflowClient

MODEL_NAME = "yolo-detector"
CHAMPION_ALIAS = "champion"


def champion_exists() -> bool:
    """Return whether the registered model carries the champion alias."""
    client = MlflowClient()
    models = client.search_registered_models(filter_string=f"name='{MODEL_NAME}'")
    # An alias points at one model version, so its presence means a version is promoted.
    aliases = models[0].aliases if models else {}
    return CHAMPION_ALIAS in aliases


def main() -> None:
    """Print whether the registered model carries the champion alias."""
    if champion_exists():
        print("Champion! Ready for deployment")
    else:
        print("No champion, not ready for deployment")


if __name__ == "__main__":
    main()
