"""FastAPI serving with bounded multipart uploads and explicit readiness."""

import asyncio
import logging
import math
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal, Protocol

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.formparsers import MultiPartException
from starlette.requests import ClientDisconnect
from starlette.types import ASGIApp, Message, Receive, Scope, Send

LOGGER = logging.getLogger(__name__)
CLASS_NAMES = ("healthy", "multiple_diseases", "rust", "scab")
MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_BATCH_REQUEST_BYTES = 32 * 1024 * 1024
MAX_BATCH_SIZE = 10
MULTIPART_OVERHEAD_BYTES = 64 * 1024
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
MEDIA_MAGIC = {"image/jpeg": b"\xff\xd8\xff", "image/png": PNG_MAGIC}
Label = Literal["healthy", "multiple_diseases", "rust", "scab"]
Score = Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)]


class PredictorLike(Protocol):
    """Interface to a fitted image classifier."""

    class_names: tuple[str, ...]

    def predict(self, images: list[bytes]) -> list[dict[str, Any]]:
        """Classify a list of validated image byte strings in order."""
        ...


class ClassScores(BaseModel):
    """Required softmax score for each of the checkpoint's four classes."""

    model_config = ConfigDict(extra="forbid")
    healthy: Score
    multiple_diseases: Score
    rust: Score
    scab: Score


class Prediction(BaseModel):
    """Four softmax scores and the winning class; scores are not calibrated."""

    model_config = ConfigDict(extra="forbid")
    label: Label
    confidence: Score
    probabilities: ClassScores

    @model_validator(mode="after")
    def check_score_vector(self) -> "Prediction":
        """Ensure the output covers the four classes and has a coherent argmax."""
        scores = self.probabilities.model_dump()
        if not math.isclose(sum(scores.values()), 1, abs_tol=1e-4):
            raise ValueError("Class scores must sum to one")
        if not (
            math.isclose(self.confidence, scores[self.label], abs_tol=1e-5)
            and math.isclose(self.confidence, max(scores.values()), abs_tol=1e-5)
        ):
            raise ValueError("Label and confidence must match the winning score")
        return self


class BatchPrediction(BaseModel):
    """Predictions in the order of their multipart images."""

    predictions: list[Prediction]


class Health(BaseModel):
    """Liveness is independent of whether a genuine checkpoint is installed."""

    status: Literal["ok", "unready"]
    model_ready: bool


class UploadLimits:
    """Stop oversized uploads while streaming, including chunked requests."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return
        route = scope["path"].rstrip("/").rsplit("/", 1)[-1]
        if route not in {"predict", "predict-batch"}:
            await self.app(scope, receive, send)
            return
        limit = (
            MAX_IMAGE_BYTES + MULTIPART_OVERHEAD_BYTES
            if route == "predict"
            else MAX_BATCH_REQUEST_BYTES
        )
        if any(
            key == b"content-length" and len(value) <= 20 and value.isdigit() and int(value) > limit
            for key, value in scope["headers"]
        ):
            response = JSONResponse(
                status_code=413, content={"detail": "Upload exceeds the request size limit."}
            )
            await response(scope, receive, send)
            return
        size = 0

        async def bounded_receive() -> Message:
            nonlocal size
            message = await receive()
            size += len(message.get("body", b""))
            if size > limit:
                scope.setdefault("state", {})["upload_limit_exceeded"] = True
                # Starlette safely closes partially spooled files on parser failures.
                raise MultiPartException("Upload exceeds the request size limit.")
            return message

        await self.app(scope, bounded_receive, send)


async def _read_images(request: Request, *, multiple: bool) -> list[bytes]:
    """Read only the expected file fields without retaining filenames."""
    form_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if form_type != "multipart/form-data":
        raise HTTPException(status_code=415, detail="Use multipart/form-data for image uploads.")
    field = "files" if multiple else "file"
    maximum = MAX_BATCH_SIZE if multiple else 1
    try:
        async with request.form(max_files=maximum, max_fields=0) as form:
            items = form.getlist(field)
            if set(form.keys()) != {field} or not 1 <= len(items) <= maximum:
                raise HTTPException(
                    status_code=400,
                    detail=f"Use the {field!r} multipart field and include between 1 and {maximum} images.",
                )
            images = []
            for item in items:
                if not isinstance(item, UploadFile):
                    raise HTTPException(status_code=400, detail="Expected file uploads.")
                media = (item.content_type or "").split(";", 1)[0].strip().lower()
                if media not in MEDIA_MAGIC:
                    raise HTTPException(
                        status_code=415, detail="Only JPEG and PNG images are supported."
                    )
                if item.size is not None and item.size > MAX_IMAGE_BYTES:
                    raise HTTPException(
                        status_code=413, detail="An image exceeds the per-file size limit."
                    )
                image = await item.read(MAX_IMAGE_BYTES + 1)
                if len(image) > MAX_IMAGE_BYTES:
                    raise HTTPException(
                        status_code=413, detail="An image exceeds the per-file size limit."
                    )
                if not image or not image.startswith(MEDIA_MAGIC[media]):
                    raise HTTPException(
                        status_code=400, detail="An image does not match its declared format."
                    )
                images.append(image)
            return images
    except StarletteHTTPException as error:
        if getattr(request.state, "upload_limit_exceeded", False):
            raise HTTPException(
                status_code=413, detail="Upload exceeds the request size limit."
            ) from None
        if isinstance(error, HTTPException):
            # These errors are generated above, with no untrusted filenames or metadata.
            raise
        raise HTTPException(
            status_code=400, detail="Invalid multipart upload or too many images."
        ) from None
    except (ClientDisconnect, ValueError, MultiPartException):
        if getattr(request.state, "upload_limit_exceeded", False):
            raise HTTPException(
                status_code=413, detail="Upload exceeds the request size limit."
            ) from None
        raise HTTPException(status_code=400, detail="Invalid multipart upload.") from None


def _load_predictor() -> PredictorLike:
    from src.predict import Predictor

    return Predictor.load()


def _multipart_openapi(field: str, *, multiple: bool) -> dict[str, Any]:
    file = {"type": "string", "format": "binary"}
    value = (
        {"type": "array", "minItems": 1, "maxItems": MAX_BATCH_SIZE, "items": file}
        if multiple
        else file
    )
    return {
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "properties": {field: value},
                        "required": [field],
                        "additionalProperties": False,
                    }
                }
            },
        }
    }


def create_app(model_loader: Callable[[], PredictorLike] | None = None) -> FastAPI:
    """Build the server and load the configured checkpoint once per process."""
    adapter = TypeAdapter(list[Prediction])

    @asynccontextmanager
    async def lifespan(server: FastAPI):
        server.state.predictor = None
        server.state.upload_slots = asyncio.Semaphore(2)
        server.state.predict_lock = asyncio.Lock()
        try:
            predictor = (model_loader or _load_predictor)()
            if tuple(predictor.class_names) != CLASS_NAMES:
                raise ValueError("Checkpoint class mapping does not match the application")
            server.state.predictor = predictor
            LOGGER.info("Apple leaf classifier ready.")
        except FileNotFoundError:
            LOGGER.info("Apple leaf model not installed; prediction endpoints are unavailable.")
        except Exception as error:
            LOGGER.error("Apple leaf model could not load (%s).", type(error).__name__)
        try:
            yield
        finally:
            server.state.predictor = None

    server = FastAPI(
        title="Apple Leaf Image Classifier",
        version="1.0.0",
        description="Recognize four visual classes seen in the research dataset, not calibrated diagnoses.",
        lifespan=lifespan,
    )
    server.add_middleware(UploadLimits)

    async def score(request: Request, *, multiple: bool) -> list[Prediction]:
        predictor = getattr(request.app.state, "predictor", None)
        if predictor is None:
            raise HTTPException(status_code=503, detail="A trained checkpoint is not available.")
        from src.preprocessing import InvalidImage

        async with request.app.state.upload_slots:
            images = await _read_images(request, multiple=multiple)
            try:
                async with request.app.state.predict_lock:
                    raw = await run_in_threadpool(predictor.predict, images)
            except InvalidImage:
                raise HTTPException(
                    status_code=400, detail="An image could not be decoded or exceeds its limits."
                ) from None
            except Exception as error:
                LOGGER.error("Classification failed (%s).", type(error).__name__)
                raise HTTPException(
                    status_code=500, detail="Image classification failed."
                ) from None
            try:
                results = adapter.validate_python(raw)
                if len(results) != len(images):
                    raise ValueError("Unexpected prediction count")
            except (ValueError, ValidationError):
                LOGGER.error("Classifier returned invalid results.")
                raise HTTPException(
                    status_code=500, detail="Image classification failed."
                ) from None
        return results

    @server.get("/health", response_model=Health)
    def health(request: Request) -> Health:
        """Check service liveness and indicate checkpoint readiness."""
        ready = getattr(request.app.state, "predictor", None) is not None
        return Health(status="ok" if ready else "unready", model_ready=ready)

    @server.get(
        "/ready", response_model=Health, responses={503: {"description": "Checkpoint unavailable"}}
    )
    def ready(request: Request) -> Health | JSONResponse:
        """Return HTTP 503 until the classifier can serve genuine predictions."""
        status = health(request)
        if not status.model_ready:
            return JSONResponse(status_code=503, content=status.model_dump())
        return status

    errors = {
        400: {"description": "Invalid multipart input or unreadable image"},
        413: {"description": "Upload exceeds its size limit"},
        415: {"description": "Unsupported media type"},
        500: {"description": "Classifier failure"},
        503: {"description": "Trained checkpoint not available"},
    }

    @server.post(
        "/predict",
        response_model=Prediction,
        responses=errors,
        openapi_extra=_multipart_openapi("file", multiple=False),
    )
    async def predict(request: Request) -> Prediction:
        """Classify one JPEG or PNG from the multipart field named file."""
        return (await score(request, multiple=False))[0]

    @server.post(
        "/predict-batch",
        response_model=BatchPrediction,
        responses=errors,
        openapi_extra=_multipart_openapi("files", multiple=True),
    )
    async def predict_batch(request: Request) -> BatchPrediction:
        """Classify up to ten images using repeated multipart fields named files."""
        return BatchPrediction(predictions=await score(request, multiple=True))

    return server


app = create_app()
