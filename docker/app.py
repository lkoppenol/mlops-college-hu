"""Serve the exported champion model over HTTP.

Run with: uv run --extra cpu gunicorn --chdir docker --bind 0.0.0.0:8080 app:app
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import mlflow.pyfunc
from flask import Flask, abort, request

# The Docker image bakes the champion artifact at /app/model. Locally, point
# MODEL_PATH at an exported copy such as docker/model.
MODEL_PATH = Path(os.environ.get("MODEL_PATH", "/app/model"))

app = Flask(__name__)
model = mlflow.pyfunc.load_model(str(MODEL_PATH))


@app.get("/")
def index() -> dict[str, str]:
    """Describe how to call the service."""
    return {"message": "POST an image file in the 'image' field to /predict"}


@app.get("/health")
def health() -> dict[str, str]:
    """Report that the service and its model are loaded."""
    return {"status": "ok"}


@app.post("/predict")
def predict() -> dict[str, list]:
    """Run the model on an uploaded image and return its detections."""
    image = request.files.get("image")
    if image is None:
        abort(400, description="Send an image file in the 'image' field")
    suffix = Path(image.filename or "image.jpg").suffix or ".jpg"
    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
        image.save(tmp.name)
        detections = model.predict([tmp.name])[0]
    return {"detections": detections}


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)
