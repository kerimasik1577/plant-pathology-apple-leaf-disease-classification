"""Streamlit Community Cloud entry point, using the same trusted classifier."""

import hashlib
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
from typing import Any
from urllib.request import urlopen

import streamlit as st

from app.streamlit_app import _multipart, main, preview_image
from src.predict import Predictor
from src.preprocessing import InvalidImage

LOGGER = logging.getLogger(__name__)
CHECKPOINT_SOURCE = (
    "https://raw.githubusercontent.com/kerimasik1577/"
    "plant-pathology-apple-leaf-disease-classification/"
    "49e184e2c1db88dc5d48d426c7921a3878c91b3e/best_plant_model.pth"
)
CHECKPOINT_SHA256 = "47e33f179a965a3ececd25f952c6fd1c067ab9f083685f43280c85cfbab8f896"
CHECKPOINT_MAX_BYTES = 20 * 1024 * 1024


def checksum(path: Path) -> str:
    """Compute the expected digest without deserializing weights."""
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


@st.cache_resource(show_spinner="Preparing the classifier…")
def load_predictor() -> Predictor:
    """Cache a single checked CPU model across Streamlit sessions."""
    import torch

    torch.set_num_threads(1)
    override = os.getenv("MODEL_ARTIFACT")
    if override:
        return Predictor.load(override)
    cache = Path(gettempdir()) / "apple-leaf-model"
    cache.mkdir(mode=0o700, exist_ok=True)
    weights = cache / f"{CHECKPOINT_SHA256}.pth"
    if not weights.is_file() or checksum(weights) != CHECKPOINT_SHA256:
        with TemporaryDirectory(dir=cache) as location:
            pending = Path(location) / "download.pth"
            remaining = CHECKPOINT_MAX_BYTES
            with urlopen(CHECKPOINT_SOURCE, timeout=25) as response, pending.open("wb") as output:
                while chunk := response.read(131072):
                    remaining -= len(chunk)
                    if remaining < 0:
                        raise ValueError("Checkpoint exceeds expected size.")
                    output.write(chunk)
            if checksum(pending) != CHECKPOINT_SHA256:
                raise ValueError("Checkpoint did not match the known SHA-256.")
            pending.replace(weights)
    return Predictor.load(weights)


def classify_hosted(
    _url: str, uploads: list[tuple[bytes, str]], *, multiple: bool = False
) -> dict[str, Any]:
    """Run the portfolio demo in one service without forwarding photos to another host."""
    _multipart(uploads, multiple=multiple)
    # Match the standalone API's format check for all files in a batch.
    for payload, media_type in uploads:
        preview_image(payload, media_type)
    try:
        predictions = load_predictor().predict([payload for payload, _ in uploads])
    except InvalidImage:
        raise ValueError("The demo could not read one or more JPEG or PNG images.") from None
    except Exception:
        LOGGER.exception("The hosted classifier could not load or run.")
        raise ValueError("The hosted classifier is temporarily unavailable.") from None
    return {"predictions": predictions} if multiple else predictions[0]


if __name__ == "__main__":
    main(classify_hosted)
