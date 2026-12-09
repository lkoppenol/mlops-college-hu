FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /uvx /bin/

# opencv-python, installed by ultralytics, imports these shared libraries.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project --extra cpu

COPY docker/app.py ./docker/app.py
# Exported with:
# uv run --extra cpu mlflow artifacts download -u models:/yolo-detector@champion -d docker/model
COPY docker/model ./model

EXPOSE 8080
CMD ["uv", "run", "--no-sync", "gunicorn", "--chdir", "/app/docker", "--bind", "0.0.0.0:8080", "app:app"]
