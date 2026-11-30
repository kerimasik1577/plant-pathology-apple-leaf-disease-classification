"""Preview apple-leaf images and send explicit classification requests to the API."""

import io
import json
import os
import uuid
import warnings
from collections.abc import Callable, Iterable
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from PIL import Image, ImageOps, UnidentifiedImageError

MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_BATCH_BYTES = 32 * 1024 * 1024
MAX_IMAGE_PIXELS = 30_000_000
MAX_BATCH = 10
MEDIA_FORMATS = {"image/jpeg": ("JPEG", "jpg"), "image/png": ("PNG", "png")}
LABELS = ("healthy", "multiple_diseases", "rust", "scab")
HUMAN_LABELS = {
    "healthy": "Healthy",
    "multiple_diseases": "Multiple diseases",
    "rust": "Rust",
    "scab": "Scab",
}


def preview_image(payload: bytes, media_type: str) -> bytes:
    """Decode only the two accepted formats and prepare a small display copy."""
    if media_type not in MEDIA_FORMATS:
        raise ValueError("Choose a JPEG or PNG image.")
    if not payload or len(payload) > MAX_IMAGE_BYTES:
        raise ValueError("Each image must be nonempty and at most 12 MiB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(payload), formats=("JPEG", "PNG")) as source:
                if source.format != MEDIA_FORMATS[media_type][0]:
                    raise ValueError("The image type does not match the file.")
                if getattr(source, "is_animated", False):
                    raise ValueError("Choose a single-frame JPEG or PNG image.")
                if source.width * source.height > MAX_IMAGE_PIXELS:
                    raise ValueError("Choose an image no larger than 30 million pixels.")
                source.thumbnail((512, 512))
                image = ImageOps.exif_transpose(source).convert("RGB")
                output = io.BytesIO()
                image.save(output, format="JPEG", quality=85)
                return output.getvalue()
    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ):
        raise ValueError("Could not preview this JPEG or PNG.") from None


class NoRedirect(HTTPRedirectHandler):
    """Do not forward photos if the configured API redirects elsewhere."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def _multipart(
    uploads: list[tuple[bytes, str]], *, multiple: bool
) -> tuple[str, tuple[bytes, ...], int]:
    """Encode only neutral filenames; stream chunks without joining the full body."""
    if not 1 <= len(uploads) <= (MAX_BATCH if multiple else 1):
        raise ValueError(f"Select between 1 and {MAX_BATCH if multiple else 1} images.")
    boundary = uuid.uuid4().hex
    field = "files" if multiple else "file"
    chunks: list[bytes] = []
    for index, (payload, media_type) in enumerate(uploads, start=1):
        if media_type not in MEDIA_FORMATS:
            raise ValueError("Choose JPEG or PNG images.")
        if not payload or len(payload) > MAX_IMAGE_BYTES:
            raise ValueError("Each image must be nonempty and at most 12 MiB.")
        _, extension = MEDIA_FORMATS[media_type]
        header = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{field}"; filename="leaf_{index:02d}.{extension}"\r\n'
            f"Content-Type: {media_type}\r\n\r\n"
        )
        chunks.extend((header.encode("ascii"), payload, b"\r\n"))
    chunks.append(f"--{boundary}--\r\n".encode("ascii"))
    size = sum(map(len, chunks))
    if multiple and size > MAX_BATCH_BYTES:
        raise ValueError("The batch, including upload overhead, must not exceed 32 MiB.")
    return boundary, tuple(chunks), size


def classify(
    url: str, uploads: list[tuple[bytes, str]], *, multiple: bool = False
) -> dict[str, Any]:
    """Call only the configured model API for a user-submitted image or batch."""
    boundary, chunks, size = _multipart(uploads, multiple=multiple)
    route = "/predict-batch" if multiple else "/predict"
    request = Request(
        url.rstrip("/") + route,
        data=iter(chunks),
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Content-Length": str(size),
            "Accept": "application/json",
        },
        method="POST",
    )
    try:
        with build_opener(NoRedirect()).open(request, timeout=60) as response:
            result = json.load(response)
    except HTTPError as error:
        if error.code == 503:
            raise ValueError("The API is running but has no usable trained checkpoint.") from None
        if error.code == 413:
            raise ValueError("The upload exceeds the image or batch size limit.") from None
        if error.code in (400, 415, 422):
            raise ValueError("The API could not read one or more JPEG or PNG images.") from None
        raise ValueError(
            f"The classifier could not finish the request (HTTP {error.code})."
        ) from None
    except (URLError, TimeoutError, OSError) as error:
        raise ValueError(
            "The classification API is unavailable. Make sure it is running."
        ) from error
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("The API returned an unreadable response.") from error
    if not isinstance(result, dict):
        raise ValueError("The API returned an unexpected response.")
    return result


def _uploads(files: Iterable[Any]) -> list[tuple[bytes, str]]:
    return [(file.getvalue(), file.type) for file in files]


def main(classifier: Callable[..., dict[str, Any]] = classify) -> None:
    """Render previews and softmax scores without simulating missing predictions."""
    import pandas as pd
    import streamlit as st

    st.set_page_config(page_title="Apple leaf classifier", page_icon="🍃", layout="wide")
    st.title("Apple leaf classifier")
    st.write(
        "Upload a photo of an apple leaf to see which of the four research dataset classes "
        "the trained model scores highest."
    )
    st.caption(
        "Research demo, not a plant-health diagnosis. Scores are uncalibrated model outputs."
    )
    destination = "the configured model API" if classifier is classify else "the hosted demo"
    st.caption(
        f"The classifier runs on {destination} only when you select Classify. "
        "Use JPEG or PNG, up to 12 MiB and 30 million pixels per image. "
        "Only upload images you are permitted to share."
    )
    api_url = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000")
    single, batch = st.tabs(["One leaf", "Batch classification"])

    def show_preview(file: Any) -> bool:
        try:
            preview = preview_image(file.getvalue(), file.type)
        except ValueError as error:
            st.warning(str(error))
            return False
        st.image(preview, caption="Upload preview", width=400)
        return True

    with single:
        file = st.file_uploader(
            "Apple-leaf image", type=["jpg", "jpeg", "png"], key="single", max_upload_size=12
        )
        valid = file is not None and show_preview(file)
        if st.button("Classify image", type="primary", disabled=not valid) and file is not None:
            try:
                with st.spinner("Classifying…"):
                    result = classifier(api_url, _uploads([file]))
            except ValueError as error:
                st.error(str(error))
            else:
                first, second = st.columns(2)
                first.metric("Predicted class", HUMAN_LABELS[result["label"]])
                second.metric("Highest model score", f"{result['confidence']:.1%}")
                scores = pd.DataFrame(
                    {
                        "Class": [HUMAN_LABELS[label] for label in LABELS],
                        "Model score": [result["probabilities"][label] for label in LABELS],
                    }
                )
                st.bar_chart(scores, x="Class", y="Model score", horizontal=True)

    with batch:
        st.write(
            "Select up to 10 images. The entire multipart batch must be no larger than 32 MiB."
        )
        files = st.file_uploader(
            "Apple-leaf images",
            type=["jpg", "jpeg", "png"],
            key="batch",
            accept_multiple_files=True,
        )
        valid_count = bool(files) and len(files) <= MAX_BATCH
        if files:
            if not valid_count:
                st.warning("Select no more than 10 images.")
            else:
                choice = st.selectbox(
                    "Preview", range(len(files)), format_func=lambda i: f"Image {i + 1}"
                )
                show_preview(files[choice])
        if st.button("Classify batch", type="primary", disabled=not valid_count) and files:
            try:
                with st.spinner("Classifying…"):
                    response = classifier(api_url, _uploads(files), multiple=True)
            except ValueError as error:
                st.error(str(error))
            else:
                records = [
                    {
                        "Image": index,
                        "Predicted class": HUMAN_LABELS[result["label"]],
                        **{HUMAN_LABELS[label]: result["probabilities"][label] for label in LABELS},
                    }
                    for index, result in enumerate(response["predictions"], start=1)
                ]
                st.dataframe(
                    records,
                    hide_index=True,
                    column_config={
                        label: st.column_config.NumberColumn(label, format="percent")
                        for label in HUMAN_LABELS.values()
                    },
                )


if __name__ == "__main__":
    main()
