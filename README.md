# MLOps College HU

A teaching repository for **MLflow**, **YOLO object detection**, **model versioning**, and
**Docker deployment**. The goal is a complete local workflow: download a dataset, train a
model, track the experiment, register a version, and serve it in a container.

The repository is built step by step. It currently contains the uv project setup and the
dataset downloader; training, registration, and deployment are added in follow-up steps.

## Requirements

- [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 automatically)
- Docker, for the deployment step later

## Quickstart

### 1. Install uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

On Windows, follow the [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/).

### 2. Install dependencies

```bash
uv sync
```

### 3. Download the dataset

```bash
uv run download_data.py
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

Use `uv run download_data.py --force` to download the data again. The `data/` directory is
ignored by git, so every clone downloads its own copy.

## Why COCO8?

Many YOLO datasets are hundreds of megabytes, which makes a teaching repository slow to clone,
slow to download, and slow to train. COCO8 keeps all of that out of the way:

- **Tiny**: the archive is about 433 KB and contains 8 images, so downloads and training runs
  take seconds instead of hours.
- **Labeled**: every image has a YOLO `.txt` label file with class id and normalized box
  coordinates, so no conversion step is needed.
- **Public and stable**: the images come from the official Ultralytics release asset, with no
  account, API key, or Roboflow workspace required.
- **Real split**: COCO8 provides 4 train and 4 val images. This downloader maps the val split
  to `test`, which gives the `train/` and `test/` folders requested for the exercise.
- **Standard classes**: labels use the regular 80 COCO class names, so the resulting
  `data.yaml` works with any YOLO training command.

The trade-off is that 8 images cannot teach model accuracy. That is intentional: this
repository teaches the **MLOps workflow** (tracking, versioning, deployment), so the dataset
should be the least interesting part. For a slightly larger run, COCO128 (about 7 MB) works
too, but its validation split reuses the training images, which makes it less honest as a
test set. The Ultralytics African Wildlife dataset (about 100 MB, 4 classes) has a proper
train/val/test split if you later want a more realistic benchmark.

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
command runs. Because COCO8 only provides a train/val split, both `val` and `test` point at
the 4-image test folder.

## Developing with AI agents

Coding agents should read [AGENTS.md](AGENTS.md) before making changes. It documents the
toolchain, the commands, the project structure, and the style rules for this repository.
