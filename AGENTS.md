# AGENTS.md

Instructions for coding agents working in this repository.

## Project overview

This is a teaching repository for MLflow, YOLO object detection, model versioning, and Docker deployment. It demonstrates one complete local workflow: train a YOLO model, track the experiment, register a model version, and serve it in a container. Every change should make these concepts easier for a newcomer to understand.

## Toolchain

- Python 3.12.
- `uv` for dependency and environment management. Use `uv` only: no pip commands and no manual virtualenv activation. Sync with `uv sync`; on an NVIDIA machine, switch the PyTorch index URL in `pyproject.toml` to the CUDA 12.6 index first (see the README).
- Docker for deployment.
- Everything runs locally. MLflow is a Python dependency, not a container: run metadata and registered models live in `mlflow.db`, while artifacts live in `mlruns/`. There are no cloud services.

## Common commands

```bash
uv sync                                # install dependencies (CPU PyTorch by default)
uv run train.py                        # train the YOLO model and print performance
uv run train_and_save.py               # train, log to MLflow, and register the model
uv run mlflow ui --port 5000           # open the tracking UI at http://localhost:5000
uv run check_champion.py               # check whether a version has the champion alias
uv run infer.py <image>                # run the champion model on an image path
uv run mlflow artifacts download -u models:/yolo-detector@champion -d docker/model
                                       # export the champion for the Docker build
docker build -t yolo-mlflow .          # build the inference image
docker run -p 8080:8080 yolo-mlflow    # serve the model at http://localhost:8080
```

On an NVIDIA machine, change the `pytorch` index URL in `pyproject.toml` to
`https://download.pytorch.org/whl/cu126` and run `uv sync` again.

macOS is pinned to older wheels (torch 2.2.2, torchvision 0.17.2, numpy 1.26,
opencv 4.10) so Intel Macs and outdated macOS releases keep working. `uv sync`
selects them automatically; do not remove the macOS constraints.

## Project structure

```text
src/          Shared Python code: training/evaluation and the MLflow model wrapper
models/       Base YOLO weights downloaded during training (ignored by git)
runs/         YOLO training outputs from each run (ignored by git)
mlflow.db     Local MLflow SQLite store with runs and registered model versions (ignored by git)
mlruns/       Local MLflow artifact store (ignored by git)
docker/       Flask inference service; docker/model holds the exported champion (ignored by git)
train.py           Trains YOLO and prints performance without MLflow
train_and_save.py  Trains YOLO, logs to MLflow, and registers the model
check_champion.py  Checks whether the registered model has the champion alias
infer.py           Runs inference with the champion model on an image path
Dockerfile    Builds the inference image with the exported champion model
```

## Code style

- Add type hints to all functions.
- Add a docstring to every public function.
- Keep files small: under 150 lines.
- Prefer plain, linear code. Do not add clever abstractions.
- Comments should explain the MLflow concept being demonstrated, not restate what the code does.

## Do not

- Do not add new dependencies without justifying them in the pull request.
- Do not use cloud services: no remote tracking server, no S3 artifact store, no managed model registry.
- Do not introduce CI/CD, pre-commit hooks, or formatting configuration beyond the basics.
- Do not hide simple steps behind wrappers, scripts, or Makefiles.

## Docs rule

Every script must be readable top-to-bottom by a newcomer. If a step needs context, add it as a comment in the script or as a section in the README. Never rely on hidden magic.
