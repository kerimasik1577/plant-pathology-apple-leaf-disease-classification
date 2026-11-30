"""Exercise the actual image transform, label schema, and model artifact paths."""

import io

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.data_ingestion import read_labels, split_labels
from src.evaluate import class_weights
from src.model import PlantClassifier
from src.predict import Predictor
from src.preprocessing import InvalidImage, inference_tensor, transform_for
from src.settings import ARCHITECTURE, CLASS_NAMES, load_config


def example_image(color=(180, 120, 50), format="PNG"):
    target = io.BytesIO()
    Image.new("RGB", (83, 65), color).save(target, format=format)
    return target.getvalue()


def test_resize_normalization_and_channel_order():
    config = load_config()
    image = config["image"]
    tensor = inference_tensor(example_image(), image, transform_for(image))
    assert tensor.shape == (3, 256, 256)
    assert tensor.dtype == torch.float32
    expected = (np.array([180, 120, 50]) / 255.0 - image["mean"]) / image["std"]
    np.testing.assert_allclose(tensor[:, 0, 0].numpy(), expected, atol=1e-6, rtol=0)
    with pytest.raises(InvalidImage):
        inference_tensor(b"not a picture", image, transform_for(image))
    with pytest.raises(InvalidImage):
        inference_tensor(example_image(), {**image, "max_pixels": 1000}, transform_for(image))


def test_raw_state_and_bundle_share_predictions(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = PlantClassifier(ARCHITECTURE, 4, pretrained=False)
    settings = load_config()["image"]
    original = tmp_path / "legacy.pth"
    bundled = tmp_path / "bundle.pt"
    torch.save(model.state_dict(), original)
    torch.save(
        {
            "version": 1,
            "architecture": ARCHITECTURE,
            "image": settings,
            "classes": list(CLASS_NAMES),
            "state_dict": model.state_dict(),
        },
        bundled,
    )
    images = [example_image(), example_image(color=(50, 80, 125), format="JPEG")]
    scores = Predictor.load(original).predict(images)
    new = Predictor.load(bundled).predict(images)
    assert scores == new
    for prediction in scores:
        assert list(prediction["probabilities"]) == list(CLASS_NAMES)
        assert sum(prediction["probabilities"].values()) == pytest.approx(1)
        assert prediction["confidence"] == prediction["probabilities"][prediction["label"]]


def test_data_contract_split_and_normalized_weights(tmp_path):
    config = load_config()
    (tmp_path / "images").mkdir()
    rows = []
    for label, name in enumerate(CLASS_NAMES):
        for j in range(5):
            identifier = f"Train_{label}_{j}"
            im = example_image((40 + 30 * label, 26 + 29 * j, 90 + 4 * label * j), format="JPEG")
            (tmp_path / "images" / f"{identifier}.jpg").write_bytes(im)
            rows.append({"image_id": identifier, **{c: int(c == name) for c in CLASS_NAMES}})
    path = tmp_path / "train.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    a, b = split_labels(tmp_path, config)
    assert not set(a["image_id"]) & set(b["image_id"])
    assert not set(a["sha256"]) & set(b["sha256"])
    np.testing.assert_allclose(class_weights(a["label"].tolist(), 4).numpy(), np.repeat(0.25, 4))
    rows[0]["scab"] = 1
    pd.DataFrame(rows).to_csv(path, index=False)
    with pytest.raises(ValueError, match="exactly one class"):
        read_labels(tmp_path, config)


def test_missing_checkpoint_never_returns_a_prediction(tmp_path):
    with pytest.raises(FileNotFoundError):
        Predictor.load(tmp_path / "missing.pt")
