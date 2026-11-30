"""Bounded image decoding and notebook-compatible transforms."""

import io
import warnings
from typing import Any

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image, UnidentifiedImageError


class InvalidImage(ValueError):
    """The supplied image is corrupt or outside the supported image contract."""


def decode_image(payload: bytes, settings: dict[str, Any]) -> np.ndarray:
    """Decode a single, bounded JPEG or PNG as notebook-style RGB pixels."""
    if not 0 < len(payload) <= settings["max_bytes"]:
        raise InvalidImage("Image is empty or exceeds the byte limit.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(payload)) as image:
                if image.format not in {"JPEG", "PNG"} or getattr(image, "is_animated", False):
                    raise InvalidImage("Use one JPEG or PNG image.")
                if image.width * image.height > settings["max_pixels"]:
                    raise InvalidImage("Image pixel count exceeds the limit.")
                image.load()
        bgr = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise InvalidImage("The image could not be decoded.")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except (
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        UnidentifiedImageError,
        OSError,
        SyntaxError,
        cv2.error,
    ) as error:
        raise InvalidImage("Invalid or unsupported image content.") from error


def transform_for(
    image: dict[str, Any], augmentation: dict[str, Any] | None = None, *, seed: int | None = None
) -> A.Compose:
    """Build the shared resize/normalize/tensor path with optional train-only augmentation."""
    size = image["size"]
    operations = [A.Resize(size, size, interpolation=cv2.INTER_LINEAR)]
    if augmentation is not None:
        a = augmentation
        operations.extend(
            [
                A.HorizontalFlip(p=a["flip_probability"]),
                A.VerticalFlip(p=a["flip_probability"]),
                A.RandomRotate90(p=a["rotate90_probability"]),
                A.ShiftScaleRotate(
                    shift_limit=a["shift_limit"],
                    scale_limit=a["scale_limit"],
                    rotate_limit=a["rotate_limit"],
                    border_mode=cv2.BORDER_REFLECT,
                    p=a["affine_probability"],
                ),
                A.ColorJitter(
                    brightness=a["brightness"],
                    contrast=a["contrast"],
                    saturation=a["saturation"],
                    hue=a["hue"],
                    p=a["color_probability"],
                ),
                A.CoarseDropout(
                    num_holes_range=tuple(a["dropout_holes"]),
                    hole_height_range=tuple(a["dropout_height"]),
                    hole_width_range=tuple(a["dropout_width"]),
                    p=a["dropout_probability"],
                ),
            ]
        )
    operations.extend(
        [A.Normalize(mean=tuple(image["mean"]), std=tuple(image["std"])), ToTensorV2()]
    )
    return A.Compose(operations, seed=seed)


def inference_tensor(
    payload: bytes, image_settings: dict[str, Any], transform: A.Compose
) -> torch.Tensor:
    """Apply the deterministic evaluation transform to uploaded image bytes."""
    return transform(image=decode_image(payload, image_settings))["image"]
