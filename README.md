# MLOps College HU

A teaching repository for **MLflow**, **YOLO object detection**, **model versioning**, and
**Docker deployment**. The goal is a complete local workflow: download a dataset, train a
model, track the experiment, register a version, and serve it in a container.

The repository is built step by step. It currently contains the uv project setup, the local
MLflow dependency, the dataset downloader, two YOLO training scripts (one prints precision,
the other logs precision and registers the model), a champion-alias check, an inference
script, and a Docker image that serves the champion over HTTP.

## Process overview

Rectangles are processes and cylinders are artifacts:

```mermaid
flowchart TB
    subgraph training_flow["Training pipeline"]
        direction LR
        data[(Data)] --> preprocess[Preprocessing] --> training[Training] --> evaluation[Evaluation]
        evaluation -.->|"optional retrain"| training
    end

    subgraph serving_flow["Serving"]
        direction LR
        business[Business process] --> service[Inference service]
        service <--> monitoring[Monitoring]
    end

    training_flow -->|"Step 1: Registering the model"| model[(Model artifact)]
    model -->|"Step 2: Deployment"| serving_flow
```

Preprocessing turns the downloaded data into YOLO train/test folders, the train-and-save
script registers an MLflow model artifact, and that registered model is what the inference
service loads. The inference service is the Docker container in this repository; monitoring
and the business process are shown for context and are added in later steps.

## Requirements

- [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 automatically)
- Docker, to build and run the inference container

## Installation options

Choose the PyTorch build for your machine when you install dependencies:

| Machine | Command | PyTorch build |
| ------- | ------- | ------------- |
| Linux without an NVIDIA GPU | `uv sync --extra cpu` | CPU-only wheels |
| Windows without an NVIDIA GPU | `uv sync --extra cpu` | CPU-only wheels |
| macOS | `uv sync --extra cpu` | PyPI default CPU/MPS wheels |
| Linux or Windows with an NVIDIA GPU | `uv sync --extra cuda` | CUDA 12.6 wheels |

The `cpu` and `cuda` extras are mutually exclusive. Use the same extra on every `uv run`
command as well, for example `uv run --extra cpu train.py`, because uv otherwise syncs the
default dependencies again. The CUDA build needs a compatible NVIDIA driver and is not
available on macOS. The CPU build keeps downloads and the Docker image small, and the
Dockerfile always uses it.

## Quickstart

### 1. Install uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

On Windows, follow the [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/).

### 2. Install dependencies

```bash
uv sync --extra cpu
```

On a machine with an NVIDIA GPU, use `uv sync --extra cuda` instead; see
[Installation options](#installation-options).

### 3. Download the dataset

```bash
uv run --extra cpu download_data.py
```

This downloads COCO8, splits it into YOLO-format folders, and writes `data/data.yaml`:

```text
data/
├── data.yaml
├── LICENSE
├── train/
│   ├── images/   4 images
│   └── labels/   4 matching YOLO label files
└── test/
    ├── images/   4 images
    └── labels/   4 matching YOLO label files
```

Use `--images` to choose the dataset size. The small presets ship with an equal number of
train and test images, while custom counts are built from labeled COCO2017 val2017 images
with a deterministic 75/25 split:

| `--images` | Source | Train | Test | Download |
| ---------- | ------ | ----- | ---- | -------- |
| 8 (default) | COCO8 | 4 | 4 | 433 KB |
| 16 | COCO16 | 8 | 8 | 1.1 MB |
| 32 | COCO32 | 16 | 16 | 2.0 MB |
| 64 | COCO64 | 32 | 32 | 3.7 MB |
| 100-4952 | COCO2017 val2017 | 75% | 25% | 49 MB + about 0.16 MB per image |

For example, `uv run --extra cpu download_data.py --images 32` gives 16 train and 16 test
images, and `uv run --extra cpu download_data.py --images 500` gives about 375 train and 125
test images. Custom subsets take the first `N` labeled val2017 images and hold out every
fourth image for test. A 500-image subset downloads about 130 MB; the 4,952-image maximum
downloads about 860 MB and takes noticeably longer to train. Use
`uv run --extra cpu download_data.py --force` to download the data again. The `data/`
directory is ignored by git, so every clone downloads its own copy.

### 4. Train and save the model

```bash
uv run --extra cpu train_and_save.py
```

The first run downloads `yolo11n.pt` into `models/`. The script fine-tunes it for 1 epoch on
the training images, reports train and validation precision, and logs only those precision
metrics, the parameters, the training artifacts, and the best model to MLflow. Every run
samples a random learning rate (`lr0`) between `1e-4` and `1e-1` and logs it as a parameter.
It also registers the model as a new `yolo-detector` version: the first run creates version 1,
the next run creates version 2, and so on. Ultralytics' verbose training output is hidden; the
script prints only the training and evaluation steps, the sampled learning rate, and the
precision values.

To train without MLflow and only print the precision metrics, run `uv run --extra cpu train.py`.

### 5. Open the local MLflow UI

```bash
uv run --extra cpu mlflow ui --port 5000
```

Open <http://localhost:5000>, choose the `yolo-training` experiment, and inspect the run.
The **Models** tab shows the registered `yolo-detector` versions.
MLflow is installed by uv like any other Python dependency; there is no MLflow
container and no remote server.

### 6. Promote and check a champion model

Deployment should only ship a version the team trusts. Mark that version by giving it the
`champion` alias in the MLflow web interface:

1. Start the UI (`uv run --extra cpu mlflow ui --port 5000`) and open the **Models** tab.
2. Open the `yolo-detector` model and select the version you want to deploy.
3. Add an alias named `champion` to that version and save it.

Then check the registry from the command line:

```bash
uv run --extra cpu check_champion.py
```

The script prints `Champion! Ready for deployment` when a version carries the alias, and
`No champion, not ready for deployment` when no version does. The deployment step in the
next part of the course uses this check as its release gate.

### 7. Run inference with the champion model

```bash
uv run --extra cpu infer.py data/train/images/000000000009.jpg
```

The script checks for the `champion` alias, loads `models:/yolo-detector@champion` through the
same MLflow PythonModel wrapper that deployment uses, and prints each detected class with its
confidence and bounding box. Run it without an argument to use a COCO8 training image. If no
version is aliased, the script stops and points back to step 6.

### 8. Serve the champion model in a container

Export the champion artifact into the Docker build context, then build and run the image:

```bash
uv run --extra cpu mlflow artifacts download -u models:/yolo-detector@champion -d docker/model
docker build -t yolo-mlflow .
docker run -p 8080:8080 yolo-mlflow
```

The export copies only the version that carries the `champion` alias. Because the model is
baked into the image, the container needs no MLflow store, volumes, or network access. From
another terminal, check the service and send an image:

```bash
curl http://localhost:8080/health
curl -F image=@data/train/images/000000000009.jpg http://localhost:8080/predict
```

`/predict` accepts a multipart image file and returns the detections as JSON.

## Local MLflow

MLflow runs inside the same uv-managed environment as the rest of the project. The `mlflow`
command is available through `uv run`, so starting the UI does not require Docker, an account,
or a second service:

```bash
uv run --extra cpu mlflow ui --port 5000
```

MLflow 3 stores its data locally in two places:

- `mlflow.db`: experiment and run metadata plus registered model versions and aliases (SQLite)
- `mlruns/`: run artifacts such as model weights and training outputs

Both are ignored by git. `train_and_save.py` uses the same local store, so every run, metric,
and artifact stays on your machine. Docker is only used to serve the final trained model, not
to run MLflow itself.

## Training and tracking

`train.py` fine-tunes YOLO and reports train and validation precision. It does not import
MLflow or save any model.

The shared training step in `src/training.py` samples one hyperparameter per run: it draws a
learning rate on a log scale between `1e-4` and `1e-1`. Training uses an explicit `SGD`
optimizer because Ultralytics' default `optimizer="auto"` ignores `lr0` on small runs. Both
scripts print the sampled value, and `train_and_save.py` logs it as `lr0`, so each MLflow run
is a slightly different experiment that can be compared in the UI.

`train_and_save.py` uses the same training step and connects it to MLflow:

- `mlflow.set_experiment("yolo-training")` groups all training attempts.
- `mlflow.start_run()` creates one run per execution.
- Parameters such as the base model, epochs, image size, batch size, and the sampled learning
  rate (`lr0`) are logged with `mlflow.log_params`.
- Train and validation precision are logged as `train/precision` and `val/precision`.
  The scripts hide Ultralytics' verbose output and print only the training and evaluation
  steps and those precision values.
- The Ultralytics output folder (including `results.csv`, plots, and weights) is stored as
  the run's `training` artifact.
- The best weights are additionally logged as an MLflow PythonModel (`mlflow.pyfunc.log_model`)
  with the wrapper from `src/yolo_model.py`, then registered with `mlflow.register_model` as a
  new version of `yolo-detector`. Every training run adds the next version.

An alias names one version for a purpose. Give the version you want to deploy the `champion`
alias (see step 6); `check_champion.py` reports whether that alias currently exists.

Ultralytics ships its own MLflow callback. The shared training step in `src/training.py`
disables it during training so the explicit logs in `train_and_save.py` are the only ones.

Run `uv run --extra cpu train.py` for a quick performance check, or
`uv run --extra cpu train_and_save.py` to compare runs in the UI. The `runs/` and `models/`
folders are local scratch space and are ignored by git.

`infer.py` loads `models:/yolo-detector@champion` with `mlflow.pyfunc.load_model`, runs it on
the image path from the command line, and prints the detections. It refuses to run until a
version has the `champion` alias.

## Container deployment

`Dockerfile` builds the inference image from three pieces: the uv environment described by
`pyproject.toml` and `uv.lock`, the Flask service in `docker/app.py`, and the champion artifact
exported into `docker/model/`. At startup the service loads that artifact once with
`mlflow.pyfunc.load_model` and serves `/health` and `/predict`.

The champion is resolved when you export, not when the container starts. Each image is
therefore pinned to the version that was aliased at build time, and promoting a new champion
means exporting again and rebuilding. As an alternative, a service could load
`models:/yolo-detector@champion` at startup from a mounted `mlflow.db` and `mlruns/`; that
picks up promotions on restart but makes the container depend on the host store's absolute
paths.

## Why COCO8?

Many YOLO datasets are hundreds of megabytes, which makes a teaching repository slow to clone,
slow to download, and slow to train. COCO8 keeps all of that out of the way:

- **Tiny**: the default archive is about 433 KB and contains 8 images, so downloads and
  training runs take seconds instead of hours.
- **Labeled**: every image has a YOLO `.txt` label file with class id and normalized box
  coordinates, so no conversion step is needed.
- **Public and stable**: the images come from the official Ultralytics releases and the COCO
  image server, with no account, API key, or Roboflow workspace required.
- **Real split**: preset subsets provide separate train and val images, and custom subsets
  hold out every fourth val2017 image for `test`. Either way the downloader produces the
  `train/` and `test/` folders requested for the exercise.
- **Standard classes**: labels use the regular 80 COCO class names, so the resulting
  `data.yaml` works with any YOLO training command.

The trade-off is that small subsets cannot teach model accuracy. That is intentional: this
repository teaches the **MLOps workflow** (tracking, versioning, deployment), so the dataset
should be the least interesting part. Use `--images 500` or `--images 1000` when a longer
training run is useful; larger custom subsets download more data and produce more meaningful
metrics. The Ultralytics African Wildlife dataset (about 100 MB, 4 classes) has a proper
train/val/test split if you later want a different benchmark.

## Dataset configuration

`data/data.yaml` follows the standard Ultralytics dataset format:

```yaml
path: /absolute/path/to/this/repository/data
train: train/images
val: test/images
test: test/images
names:
  0: person
  ...
  79: toothbrush
```

The file is generated with an absolute path so YOLO can find the images no matter where the
command runs. Both `val` and `test` point at the test folder so training can evaluate on the
held-out images.

## Developing with AI agents

Coding agents should read [AGENTS.md](AGENTS.md) before making changes. It documents the
toolchain, the commands, the project structure, and the style rules for this repository.
