"""Produce a decoded input and reference scores from the Python inference pipeline."""

import argparse
import json
from pathlib import Path

import cv2
import torch

from src.predict import Predictor
from src.preprocessing import decode_image


def make_fixture(checkpoint: Path, image: Path, directory: Path) -> None:
    """Write only temporary test pixels and scores; do not publish them."""
    torch.set_num_threads(1)
    predictor = Predictor.load(checkpoint)
    payload = image.read_bytes()
    rgb = decode_image(payload, predictor.image)
    height, width = rgb.shape[:2]
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "sample.rgba").write_bytes(cv2.cvtColor(rgb, cv2.COLOR_RGB2RGBA).tobytes())
    (directory / "sample.json").write_text(
        json.dumps({"width": width, "height": height, "expected": predictor.predict([payload])[0]}),
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("directory", type=Path)
    arguments = parser.parse_args()
    make_fixture(arguments.checkpoint, arguments.image, arguments.directory)
