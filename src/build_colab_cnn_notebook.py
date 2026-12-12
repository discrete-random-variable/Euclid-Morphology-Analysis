"""Generate the portable Colab notebook used to start Experiment 3."""

from __future__ import annotations

from pathlib import Path

import json


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "notebooks" / "05_experiment_3_cnn_colab.ipynb"


def markdown(source: str):
    return {"cell_type": "markdown", "metadata": {}, "source": source.strip().splitlines(True)}


def code(source: str):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.strip().splitlines(True),
    }


cells = [
    markdown(
        r"""
# Experiment 3 — CNN on Euclid Q1 VIS+Y cutouts

This notebook is a **Colab development and throughput run**, not the final CNN evaluation. It uses the same tile-grouped 70/15/15 split as Experiments 1 and 2, downloads the official Q1 release files, extracts a small train/validation image sample from the 3.8 GB archive, and benchmarks a compact CNN.

The target is the continuous Zoobot-derived `smooth-or-featured_featured-or-disk_fraction`. This experiment measures how well a CNN reproduces that score; it does not establish independent morphology ground truth.

## Decisions and checkpoints

1. **Before running:** choose a Colab GPU runtime and authorize Google Drive when the notebook asks. Drive stores checkpoints; the image archive and extracted sample stay on the temporary Colab VM.
2. **After the benchmark:** use its measured throughput to confirm the full shared split is practical. The final run uses the same galaxy counts as Experiments 1 and 2 when image coverage permits.
3. **Final scoring:** validation selects the checkpoint; the tile test set is scored once after training is complete.

The development run defaults to 4,096 training and 1,024 validation galaxies, 128×128 RGB images, batch size 64, and three epochs. These are diagnostic defaults; they do not determine the final experiment.
"""
    ),
    markdown(
        "## 1. Select a GPU runtime\n\nIn Colab, choose **Runtime → Change runtime type → GPU**. Free GPU availability and session limits vary. The notebook checks the selected device before downloading the multi-gigabyte archive."
    ),
    code(
        r"""
import os
import sys
import time
import json
import hashlib
import shutil
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__)
if not torch.cuda.is_available():
    raise RuntimeError("Select Runtime > Change runtime type > GPU, then rerun this cell.")
print("GPU:", torch.cuda.get_device_name(0))
print("GPU memory (GiB):", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1))
"""
    ),
    markdown(
        r"""
## 2. Authorize persistent checkpoints

This cell asks Google to grant this notebook access to the selected Drive account. Checkpoints and the development metrics are saved under `MyDrive/euclid-cnn/`. The Q1 catalogue and image archive are downloaded to the runtime's local disk to avoid repeated small reads from Drive.
"""
    ),
    code(
        r"""
from google.colab import drive
drive.mount("/content/drive")

WORK_DIR = Path("/content/euclid_cnn")
CHECKPOINT_DIR = Path("/content/drive/MyDrive/euclid-cnn/checkpoints")
WORK_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
print("Temporary data:", WORK_DIR)
print("Persistent checkpoints:", CHECKPOINT_DIR)
print("Free runtime disk (GiB):", round(shutil.disk_usage(WORK_DIR).free / 1024**3, 1))
"""
    ),
    markdown(
        "## 3. Download and verify the official inputs\n\nThe morphology catalogue and VIS+Y cutout archive are downloaded from Zenodo v4. Checksums confirm the same release used in Experiments 1 and 2. The archive is 3.8 GB; extraction below keeps only the diagnostic sample."
    ),
    code(
        r"""
import requests
from tqdm.auto import tqdm

ZENODO_FILES = "https://zenodo.org/records/15106473/files"
FILES = {
    "morphology_catalogue.parquet": "79e7880d5989e05ec23205782c30025a",
    "cutouts_jpg_gz_arcsinh_vis_y.tar": "4cec21cfb799c1861ea9701bed5a8980",
}

def md5_file(path, chunk_size=8 * 1024 * 1024):
    digest = hashlib.md5()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()

def download_checked(filename, expected_md5):
    destination = WORK_DIR / filename
    if destination.exists() and md5_file(destination) == expected_md5:
        print(filename, "already downloaded and verified")
        return destination
    partial = destination.with_suffix(destination.suffix + ".part")
    url = f"{ZENODO_FILES}/{filename}?download=1"
    with requests.get(url, stream=True, timeout=(30, 180)) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        with open(partial, "wb") as output, tqdm(
            total=total or None, unit="B", unit_scale=True, desc=filename
        ) as progress:
            for block in response.iter_content(chunk_size=8 * 1024 * 1024):
                if block:
                    output.write(block)
                    progress.update(len(block))
    actual_md5 = md5_file(partial)
    if actual_md5 != expected_md5:
        partial.unlink(missing_ok=True)
        raise ValueError(f"Checksum mismatch for {filename}: {actual_md5}")
    partial.replace(destination)
    return destination

archive_bytes = 3_800_000_000
free_bytes = shutil.disk_usage(WORK_DIR).free
if free_bytes < archive_bytes + 1_000_000_000:
    raise RuntimeError("Not enough free runtime disk for the 3.8 GB archive plus sample files.")

catalogue_path = download_checked("morphology_catalogue.parquet", FILES["morphology_catalogue.parquet"])
archive_path = download_checked("cutouts_jpg_gz_arcsinh_vis_y.tar", FILES["cutouts_jpg_gz_arcsinh_vis_y.tar"])
print("Catalogue MB:", round(catalogue_path.stat().st_size / 1e6, 1))
print("Archive GB:", round(archive_path.stat().st_size / 1e9, 2))
"""
    ),
    markdown(
        r"""
## 4. Recreate the shared spatial split

The split uses the same two `GroupShuffleSplit` calls and random seeds as `src/prepare_common_data.py`: test seed 42, then validation seed 43. Tiles are indivisible groups, so the exact row percentages differ slightly from 70/15/15. The test rows are not used in this development run.
"""
    ),
    code(
        r"""
from sklearn.model_selection import GroupShuffleSplit

TARGET = "smooth-or-featured_featured-or-disk_fraction"
catalogue_columns = ["object_id", "id_str", "tile_index", TARGET]
catalogue = pd.read_parquet(catalogue_path, columns=catalogue_columns)
if catalogue["object_id"].duplicated().any() or catalogue["id_str"].duplicated().any():
    raise ValueError("Expected unique galaxy identifiers in the morphology catalogue")

row_ids = pd.RangeIndex(len(catalogue))
splitter = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
train_val_pos, test_pos = next(splitter.split(row_ids, groups=catalogue["tile_index"]))
val_splitter = GroupShuffleSplit(n_splits=1, test_size=0.15 / 0.85, random_state=43)
train_rel, val_rel = next(
    val_splitter.split(
        train_val_pos,
        groups=catalogue.iloc[train_val_pos]["tile_index"].to_numpy(),
    )
)
train_pos = train_val_pos[train_rel]
val_pos = train_val_pos[val_rel]

catalogue["split"] = ""
catalogue.loc[train_pos, "split"] = "train"
catalogue.loc[val_pos, "split"] = "validation"
catalogue.loc[test_pos, "split"] = "test"
tile_sets = catalogue.groupby("split")["tile_index"].apply(set)
assert not (tile_sets["train"] & tile_sets["validation"])
assert not (tile_sets["train"] & tile_sets["test"])
assert not (tile_sets["validation"] & tile_sets["test"])

print(catalogue.groupby("split").agg(galaxies=("id_str", "size"), tiles=("tile_index", "nunique")))
"""
    ),
    markdown(
        "## 5. Choose and stage a small development sample\n\nThe sample is drawn only from the saved train and validation groups. The Q1 archive names cutouts as `{tile_index}_{object_id}_gz_arcsinh_vis_y.jpg`, with a negative sign in `object_id` replaced by `NEG`. This cell generates those filenames, scans the archive, and extracts only requested JPEGs."
    ),
    code(
        r"""
DEV_TRAIN_N = 4096
DEV_VALIDATION_N = 1024
IMAGE_SIZE = 128
BATCH_SIZE = 64
DEV_EPOCHS = 3

train_dev = catalogue.loc[catalogue["split"].eq("train")].sample(
    n=min(DEV_TRAIN_N, int(catalogue["split"].eq("train").sum())), random_state=2026
).copy()
valid_dev = catalogue.loc[catalogue["split"].eq("validation")].sample(
    n=min(DEV_VALIDATION_N, int(catalogue["split"].eq("validation").sum())), random_state=2027
).copy()

def image_filename(row):
    object_part = str(row["object_id"]).replace("-", "NEG")
    return f"{row['tile_index']}_{object_part}_gz_arcsinh_vis_y.jpg"

train_dev["image_name"] = train_dev.apply(image_filename, axis=1)
valid_dev["image_name"] = valid_dev.apply(image_filename, axis=1)
wanted_names = set(train_dev["image_name"]) | set(valid_dev["image_name"])
image_dir = WORK_DIR / "dev_images"
image_dir.mkdir(parents=True, exist_ok=True)
already_present = {path.name for path in image_dir.glob("*.jpg")}
remaining_names = wanted_names - already_present

found_names = set()
member_examples = []
with tarfile.open(archive_path, mode="r:*") as tar:
    for member in tqdm(tar, desc="Scanning cutout archive"):
        basename = Path(member.name).name
        if len(member_examples) < 5 and member.isfile():
            member_examples.append(basename)
        if basename not in remaining_names or not member.isfile():
            continue
        source = tar.extractfile(member)
        if source is None:
            continue
        destination = image_dir / basename
        with source, open(destination, "wb") as output:
            shutil.copyfileobj(source, output)
        found_names.add(basename)

missing_names = remaining_names - found_names
if missing_names:
    raise FileNotFoundError(
        f"Could not find {len(missing_names)} selected cutouts. "
        f"First archive members: {member_examples}; expected example: {next(iter(missing_names))}"
    )

print("Train images:", len(train_dev), "Validation images:", len(valid_dev))
print("Extracted sample MB:", round(sum(p.stat().st_size for p in image_dir.glob("*.jpg")) / 1e6, 1))
print("Example image:", next(iter(wanted_names)))
"""
    ),
    markdown(
        r"""
## 6. Train a small CNN and measure throughput

The baseline reads JPEGs lazily, resizes them to 128×128 RGB, and trains a compact three-stage CNN with a sigmoid output for the 0–1 regression target. The benchmark reports validation MAE, RMSE, R², and training throughput. The test split remains untouched.
"""
    ),
    code(
        r"""
from PIL import Image
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

image_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
])

class GalaxyCutoutDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows.reset_index(drop=True)
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, index):
        row = self.rows.iloc[index]
        with Image.open(image_dir / row["image_name"]) as image:
            image = image.convert("RGB")
            image = image_transform(image)
        target = torch.tensor(float(row[TARGET]), dtype=torch.float32)
        return image, target

train_loader = DataLoader(
    GalaxyCutoutDataset(train_dev), batch_size=BATCH_SIZE, shuffle=True,
    num_workers=2, pin_memory=True, persistent_workers=True,
)
valid_loader = DataLoader(
    GalaxyCutoutDataset(valid_dev), batch_size=BATCH_SIZE, shuffle=False,
    num_workers=2, pin_memory=True, persistent_workers=True,
)

class SmallGalaxyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(128, 64), nn.ReLU(inplace=True), nn.Dropout(0.2),
            nn.Linear(64, 1), nn.Sigmoid(),
        )
    def forward(self, images):
        return self.features(images).squeeze(1)

model = SmallGalaxyCNN().to("cuda")
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
loss_function = nn.MSELoss()
scaler = torch.amp.GradScaler("cuda", enabled=True)

def run_epoch(loader, training):
    model.train(training)
    losses, y_true, y_pred = [], [], []
    start = time.perf_counter()
    context = torch.enable_grad if training else torch.no_grad
    with context():
        for images, targets in loader:
            images = images.to("cuda", non_blocking=True)
            targets = targets.to("cuda", non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                outputs = model(images)
                loss = loss_function(outputs, targets)
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            losses.append(float(loss.detach().cpu()))
            y_true.extend(targets.detach().cpu().numpy())
            y_pred.extend(outputs.detach().cpu().numpy())
    seconds = time.perf_counter() - start
    return {
        "loss": float(np.mean(losses)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "seconds": seconds,
        "images_per_second": len(loader.dataset) / seconds,
    }

history = []
for epoch in range(1, DEV_EPOCHS + 1):
    train_metrics = run_epoch(train_loader, training=True)
    validation_metrics = run_epoch(valid_loader, training=False)
    record = {"epoch": epoch, "train": train_metrics, "validation": validation_metrics}
    history.append(record)
    torch.save(
        {"epoch": epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(), "history": history},
        CHECKPOINT_DIR / "cnn_development_latest.pt",
    )
    print(json.dumps(record, indent=2))

metrics_path = CHECKPOINT_DIR / "cnn_development_metrics.json"
metrics_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
print("Saved development checkpoints and metrics to:", CHECKPOINT_DIR)
"""
    ),
    markdown(
        r"""
## Decision checkpoint — choose the final training budget

After the three-epoch run, use its measured images/second and validation MAE to choose one of:

- **Small final run:** 25,000 training galaxies, useful for a clear proof-of-concept.
- **Medium run:** 50,000–100,000 training galaxies, more representative while keeping runtime moderate.
- **Full training split:** up to 264,343 galaxies, strongest comparison but needs a longer GPU session and more image staging.

The final CNN should use the same 63,378 validation and 52,390 test galaxies as the tabular/PCA experiments wherever image availability allows. Before the final run, you will choose the training sample size and approve the expected GPU hours. We will then set final epochs using validation only, save checkpoints to Drive, and evaluate the test split once after settings are frozen.

**No final test scoring is included in this notebook.**
"""
    ),
]

# Replace the old decision prompt with the full shared-split training and one-time test cells.
cells.pop()
from colab_exp3_final_cells import final_cells

cells.extend(final_cells(markdown, code))

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"},
        "colab": {"name": "05_experiment_3_cnn_colab.ipynb", "provenance": []},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
NOTEBOOK_PATH.write_text(json.dumps(notebook, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"Wrote {NOTEBOOK_PATH}")
