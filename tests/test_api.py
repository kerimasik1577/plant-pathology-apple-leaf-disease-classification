"""Multipart, score validation, and readiness contract tests."""

import io
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import api.main as api
from app.streamlit_app import _multipart, preview_image

SCORES = {"healthy": 0.55, "multiple_diseases": 0.2, "rust": 0.1, "scab": 0.15}
SCORE = {"label": "healthy", "confidence": 0.55, "probabilities": SCORES}


def image_data(format: str = "PNG", color: str = "green") -> bytes:
    """Create a small synthetic solid-color image with no real leaf content."""
    file = io.BytesIO()
    Image.new("RGB", (24, 16), color=color).save(file, format=format)
    return file.getvalue()


class FakePredictor:
    """Explicitly injected synthetic predictor used only by these tests."""

    class_names = api.CLASS_NAMES

    def __init__(self) -> None:
        self.calls: list[list[bytes]] = []

    def predict(self, images: list[bytes]) -> list[dict[str, Any]]:
        self.calls.append(images)
        return [SCORE for _ in images]


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(api.create_app(FakePredictor)) as value:
        yield value


def test_health_readiness_and_upload_order() -> None:
    predictor = FakePredictor()
    starts: list[bool] = []
    red, green = image_data(color="red"), image_data("JPEG")

    def load() -> FakePredictor:
        starts.append(True)
        return predictor

    with TestClient(api.create_app(load)) as client:
        expected = {"status": "ok", "model_ready": True}
        assert client.get("/health").json() == client.get("/ready").json() == expected
        result = client.post("/predict", files={"file": ("sample.png", red, "image/png")})
        assert result.status_code == 200
        assert result.json() == SCORE
        batch = client.post(
            "/predict-batch",
            files=[
                ("files", ("sample.jpg", green, "image/jpeg")),
                ("files", ("sample.png", red, "image/png")),
            ],
        )
        assert batch.status_code == 200
        assert batch.json() == {"predictions": [SCORE, SCORE]}
    assert starts == [True]
    assert predictor.calls == [[red], [green, red]]


def test_missing_model_is_alive_but_never_fabricates_results(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def missing_model() -> FakePredictor:
        raise FileNotFoundError("a private model path")

    with TestClient(api.create_app(missing_model)) as client:
        life = client.get("/health")
        readiness = client.get("/ready")
        result = client.post(
            "/predict", files={"file": ("synthetic.png", image_data(), "image/png")}
        )
    assert life.status_code == 200
    assert readiness.status_code == result.status_code == 503
    assert life.json() == readiness.json() == {"status": "unready", "model_ready": False}
    assert "probabilities" not in result.json()
    assert "a private model path" not in result.text + caplog.text


@pytest.mark.parametrize(
    ("field", "sample", "mime", "expected"),
    [
        ("files", image_data(), "image/png", 400),
        ("file", b"", "image/png", 400),
        ("file", b"private bytes", "image/png", 400),
        ("file", image_data(), "image/jpeg", 400),
        ("file", image_data(), "application/octet-stream", 415),
    ],
)
def test_upload_rules_are_sanitized(
    client: TestClient, field: str, sample: bytes, mime: str, expected: int
) -> None:
    result = client.post("/predict", files={field: ("private filename", sample, mime)})
    assert result.status_code == expected
    assert "private" not in result.text


def test_multipart_format_and_number_of_files(client: TestClient) -> None:
    assert client.post("/predict", json={"file": "not a photo"}).status_code == 415
    assert (
        client.post(
            "/predict", content=b"z", headers={"Content-Type": "multipart/form-data"}
        ).status_code
        == 400
    )
    files = [("files", ("leaf.png", image_data(), "image/png"))] * (api.MAX_BATCH_SIZE + 1)
    assert client.post("/predict-batch", files=files).status_code == 400
    assert (
        client.post("/predict", files=[("file", item[1]) for item in files[:2]]).status_code == 400
    )


def test_malformed_image_hits_core_decode_validation() -> None:
    from src.preprocessing import decode_image

    class DecodingPredictor(FakePredictor):
        def predict(self, images: list[bytes]) -> list[dict[str, Any]]:
            for image in images:
                decode_image(image, {"max_bytes": api.MAX_IMAGE_BYTES, "max_pixels": 100_000})
            return super().predict(images)

    with TestClient(api.create_app(DecodingPredictor)) as client:
        broken = client.post(
            "/predict", files={"file": ("broken.png", api.PNG_MAGIC + b"broken", "image/png")}
        )
        valid = client.post("/predict", files={"file": ("okay.png", image_data(), "image/png")})
    assert broken.status_code == 400
    assert valid.status_code == 200


def test_per_image_and_streamed_aggregate_limits(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api, "MAX_IMAGE_BYTES", 128)
    oversized_image = client.post(
        "/predict", files={"file": ("leaf.jpg", image_data("JPEG"), "image/jpeg")}
    )
    assert oversized_image.status_code == 413

    monkeypatch.setattr(api, "MAX_BATCH_REQUEST_BYTES", 256)
    declared = client.post("/predict-batch", headers={"Content-Length": "257"})
    data = [b"a" * 128, b"a" * 128, b"a"]
    actual = client.post(
        "/predict-batch",
        content=iter(data),
        headers={"Content-Length": "1", "Content-Type": "multipart/form-data; boundary=large"},
    )
    assert declared.status_code == actual.status_code == 413


@pytest.mark.parametrize(
    "invalid",
    [
        {**SCORE, "label": "other"},
        {**SCORE, "confidence": 0.15},
        {**SCORE, "probabilities": {**SCORES, "healthy": 0.35}},
        {**SCORE, "probabilities": {"healthy": 1.0}},
    ],
)
def test_output_pydantic_rejects_invalid_class_scores(invalid: dict) -> None:
    class InvalidPredictor(FakePredictor):
        def predict(self, images: list[bytes]) -> list[dict[str, Any]]:
            return [invalid]

    with TestClient(api.create_app(InvalidPredictor)) as client:
        response = client.post("/predict", files={"file": ("leaf.png", image_data(), "image/png")})
    assert response.status_code == 500
    assert response.json() == {"detail": "Image classification failed."}


def test_openapi_describes_multipart_files() -> None:
    endpoints = api.create_app(FakePredictor).openapi()["paths"]
    single = endpoints["/predict"]["post"]["requestBody"]["content"]["multipart/form-data"][
        "schema"
    ]
    batch = endpoints["/predict-batch"]["post"]["requestBody"]["content"]["multipart/form-data"][
        "schema"
    ]
    assert single["properties"]["file"]["format"] == "binary"
    assert batch["properties"]["files"]["items"]["format"] == "binary"
    assert batch["properties"]["files"]["maxItems"] == 10


def test_ui_preview_and_multipart_builder() -> None:
    sample = image_data()
    view = preview_image(sample, "image/png")
    assert view.startswith(b"\xff\xd8\xff")
    with pytest.raises(ValueError, match="type does not match"):
        preview_image(sample, "image/jpeg")
    boundary, chunks, size = _multipart([(sample, "image/png")], multiple=False)
    payload = b"".join(chunks)
    assert size == len(payload)
    assert b'name="file"; filename="leaf_01.png"' in payload
    assert payload.endswith(f"--{boundary}--\r\n".encode())
