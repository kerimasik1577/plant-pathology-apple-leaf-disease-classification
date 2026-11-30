"""Load an explicit trusted checkpoint and score JPEG/PNG batches."""

import os
from math import isfinite
from pathlib import Path
from typing import Any

import torch

from .model import PlantClassifier
from .preprocessing import inference_tensor, transform_for
from .settings import ARCHITECTURE, CLASS_NAMES, ROOT, load_config


class Predictor:
    """Keep weights and deterministic preprocessing together for model serving."""

    def __init__(
        self, model: PlantClassifier, image: dict[str, Any], classes: tuple[str, ...]
    ) -> None:
        self.model = model.eval()
        self.image, self.class_names = image, classes
        self.transform = transform_for(image)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Predictor":
        """Load a native bundle or a trusted, original notebook state dict."""
        config = load_config()
        selected = Path(path or os.getenv("MODEL_ARTIFACT") or (ROOT / config["paths"]["artifact"]))
        if not selected.is_file():
            raise FileNotFoundError(
                "No model checkpoint. Train a bundle or mount the original weights."
            )
        payload = torch.load(selected, map_location="cpu", weights_only=True)
        if isinstance(payload, dict) and payload.get("version") == 1:
            classes = tuple(payload["classes"])
            arch, image, state = payload["architecture"], payload["image"], payload["state_dict"]
            if classes != CLASS_NAMES or arch != ARCHITECTURE:
                raise ValueError("Model artifact does not match the FGVC7 contract.")
            expected = config["image"]
            if (
                type(image["size"]) is not int
                or not 32 <= image["size"] <= 512
                or len(image["mean"]) != 3
                or len(image["std"]) != 3
                or not all(isfinite(value) and 0 <= value <= 1 for value in image["mean"])
                or not all(isfinite(value) and 0 < value <= 1 for value in image["std"])
            ):
                raise ValueError("Model transform metadata is not valid.")
            # Use current operational upload limits, not limits supplied by a checkpoint.
            image = {**expected, **{key: image[key] for key in ("size", "mean", "std")}}
        elif (
            isinstance(payload, dict)
            and payload
            and all(
                isinstance(key, str)
                and key.startswith("backbone.")
                and isinstance(value, torch.Tensor)
                for key, value in payload.items()
            )
        ):
            arch, image, classes, state = ARCHITECTURE, config["image"], CLASS_NAMES, payload
        else:
            raise ValueError("Invalid model checkpoint.")
        model = PlantClassifier(arch, len(classes), pretrained=False)
        model.load_state_dict(state, strict=True)
        return cls(model, image, classes)

    @torch.inference_mode()
    def predict(self, images: list[bytes]) -> list[dict[str, Any]]:
        """Return one top class and ordered softmax scores per input image."""
        if not 1 <= len(images) <= 10:
            raise ValueError("Use one to ten images per inference batch.")
        x = torch.stack(
            [inference_tensor(payload, self.image, self.transform) for payload in images]
        )
        scores = torch.softmax(self.model(x), dim=1).tolist()
        results = []
        for row in scores:
            winner = max(range(len(row)), key=row.__getitem__)
            results.append(
                {
                    "label": self.class_names[winner],
                    "confidence": row[winner],
                    "probabilities": dict(zip(self.class_names, row, strict=True)),
                }
            )
        return results
