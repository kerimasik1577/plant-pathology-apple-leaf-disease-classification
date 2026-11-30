"""Validate the original FGVC7 CSV and build a stratified, disjoint split."""

import hashlib
import logging
import re
from pathlib import Path
from typing import Any

import albumentations as A
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from .preprocessing import InvalidImage, inference_tensor

LOGGER = logging.getLogger(__name__)
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")


def read_labels(directory: Path, config: dict[str, Any]) -> pd.DataFrame:
    """Require exact one-hot labels and reject duplicate IDs or unreadable images."""
    data = config["dataset"]
    classes = data["class_names"]
    id_column = data["id_column"]
    frame = pd.read_csv(directory / data["labeled_csv"], dtype={id_column: str})
    if len(frame.columns) != len(classes) + 1 or set(frame.columns) != {id_column, *classes}:
        raise ValueError(f"Expected CSV columns: {id_column}, {', '.join(classes)}.")
    ids = frame[id_column]
    if (
        frame.empty
        or ids.isna().any()
        or not ids.is_unique
        or not ids.map(lambda identifier: bool(SAFE_ID.fullmatch(identifier))).all()
    ):
        raise ValueError("Image IDs must be nonempty, unique, and path-safe.")
    labels = frame[classes].to_numpy()
    if not np.isin(labels, (0, 1)).all() or not np.equal(labels.sum(axis=1), 1).all():
        raise ValueError("Each labeled row must have exactly one class set to 1.")
    paths = directory / data["image_dir"]
    frame = frame.copy()
    frame["label"] = np.argmax(labels, axis=1)
    frame["path"] = [paths / (i + data["extension"]) for i in ids]
    checksums = []
    for path in frame["path"]:
        if not path.is_file() or not 0 < path.stat().st_size <= config["image"]["max_bytes"]:
            raise ValueError(f"Required image is missing, empty, or too large: {path.name}")
        with path.open("rb") as source:
            checksums.append(hashlib.file_digest(source, "sha256").hexdigest())
    frame["sha256"] = checksums
    return frame


def split_labels(directory: Path, config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reproduce the original seed and stratification; refuse cross-split duplicate bytes."""
    frame = read_labels(directory, config)
    training = config["training"]
    train, val = train_test_split(
        frame,
        test_size=training["validation_fraction"],
        random_state=training["seed"],
        stratify=frame["label"],
    )
    expected = set(range(len(config["dataset"]["class_names"])))
    if set(train["label"]) != expected or set(val["label"]) != expected:
        raise ValueError("Training and validation each require every disease class.")
    if set(train["sha256"]) & set(val["sha256"]):
        raise ValueError(
            "Identical image bytes cross the split; resolve dataset duplicates before fitting."
        )
    LOGGER.info("Dataset split: %d train, %d validation.", len(train), len(val))
    return train.reset_index(drop=True), val.reset_index(drop=True)


class LeafDataset(Dataset):
    """Read validated manifest entries and apply transforms per sample."""

    def __init__(self, frame: pd.DataFrame, image: dict[str, Any], transform: A.Compose) -> None:
        self.paths = tuple(frame["path"])
        self.labels = tuple(map(int, frame["label"]))
        self.image, self.transform = image, transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path = self.paths[index]
        try:
            return inference_tensor(path.read_bytes(), self.image, self.transform), self.labels[
                index
            ]
        except (InvalidImage, OSError) as error:
            raise ValueError(f"Cannot read dataset image {path.name}.") from error
