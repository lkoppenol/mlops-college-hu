"""MLflow wrapper that turns the trained YOLO weights into a logged model."""

from __future__ import annotations

import mlflow.pyfunc


class YoloModel(mlflow.pyfunc.PythonModel):
    """Load YOLO weights from the model artifacts and run inference."""

    def load_context(self, context: mlflow.pyfunc.PythonModelContext) -> None:
        """Load the YOLO weights stored next to the MLflow model."""
        from ultralytics import YOLO

        self.model = YOLO(context.artifacts["weights"])

    def predict(
        self,
        context: mlflow.pyfunc.PythonModelContext,
        model_input: list[str],
        params: dict[str, str] | None = None,
    ) -> list[list[dict[str, str | float | list[float]]]]:
        """Return the detections for every image path in ``model_input``."""
        results = self.model.predict(list(model_input), verbose=False)
        return [
            [
                {
                    "class": result.names[int(box.cls)],
                    "confidence": float(box.conf),
                    "box_xyxy": [float(value) for value in box.xyxy[0]],
                }
                for box in result.boxes
            ]
            for result in results
        ]
