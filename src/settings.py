"""Canonical dataset and artifact configuration."""

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/config.yaml"
CLASS_NAMES = ("healthy", "multiple_diseases", "rust", "scab")
ARCHITECTURE = "tf_efficientnet_b0.ns_jft_in1k"


def load_config(path: str | Path = CONFIG) -> dict[str, Any]:
    """Load a supported version of the notebook-derived recipe."""
    with Path(path).open(encoding="utf-8") as source:
        data = yaml.safe_load(source)
    if (
        data.get("schema_version") != 1
        or tuple(data["dataset"]["class_names"]) != CLASS_NAMES
        or data["model"]["architecture"] != ARCHITECTURE
    ):
        raise ValueError(
            "Dataset classes or model architecture do not match this pipeline version."
        )
    return data
