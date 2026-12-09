"""Serve the exported champion model over HTTP.

Run with: uv run gunicorn --chdir docker --bind 0.0.0.0:8080 app:app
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

INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>YOLO object detection</title>
<style>
  body { font-family: sans-serif; max-width: 640px; margin: 2rem auto; padding: 0 1rem; }
  img { max-width: 100%; }
  li { margin: 0.25rem 0; }
</style>
</head>
<body>
<h1>YOLO object detection</h1>
<p>Upload an image and the champion model will list what it detects.</p>
<form id="form">
  <input type="file" name="image" accept="image/*" required>
  <button type="submit">Detect objects</button>
</form>
<p id="status"></p>
<img id="preview" hidden>
<ul id="detections"></ul>
<script>
const form = document.getElementById("form");
const status = document.getElementById("status");
const preview = document.getElementById("preview");
const detections = document.getElementById("detections");

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  status.textContent = "Running the model...";
  detections.innerHTML = "";
  preview.src = URL.createObjectURL(form.image.files[0]);
  preview.hidden = false;
  const response = await fetch("/predict", { method: "POST", body: new FormData(form) });
  if (!response.ok) {
    status.textContent = "Prediction failed.";
    return;
  }
  const data = await response.json();
  status.textContent = data.detections.length + " detection(s)";
  for (const detection of data.detections) {
    const box = detection.box_xyxy.map((value) => value.toFixed(0)).join(", ");
    const item = document.createElement("li");
    item.textContent = detection.class + " (" + detection.confidence.toFixed(2) + ") [" + box + "]";
    detections.appendChild(item);
  }
});
</script>
</body>
</html>"""


@app.get("/")
def index() -> str:
    """Show a small page that uploads an image and displays the detections."""
    return INDEX_HTML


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
