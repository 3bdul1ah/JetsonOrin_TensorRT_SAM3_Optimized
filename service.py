"""Single-worker HTTP inference service for EfficientSAM3 on Jetson."""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import threading
import time
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from runtime import create_model
from runtime_config import Settings, runtime_identity

LOGGER = logging.getLogger(__name__)
MAX_IMAGE_PIXELS = 40_000_000
MASK_COLORS_BGR = (
    (40, 220, 40),
    (255, 100, 30),
    (40, 70, 255),
    (0, 220, 255),
    (255, 40, 220),
    (255, 220, 40),
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings.from_env()
    app.state.settings = settings
    app.state.inference_lock = threading.Lock()
    app.state.model = await asyncio.to_thread(create_model, settings)
    app.state.ready = True
    try:
        yield
    finally:
        app.state.ready = False


app = FastAPI(
    title="EfficientSAM3 Jetson",
    version="1.0.0",
    docs_url="/docs",
    redoc_url=None,
    lifespan=lifespan,
)


@app.get("/health/live")
def live() -> dict[str, bool]:
    return {"live": True}


@app.get("/health/ready")
def ready() -> dict[str, object]:
    if not getattr(app.state, "ready", False):
        raise HTTPException(status_code=503, detail="model is not ready")
    return {
        "ready": True,
        "precision": app.state.settings.precision,
        "providers": app.state.model.all_active_providers,
    }


@app.get("/v1/runtime")
def runtime() -> dict[str, object]:
    return {
        "precision": app.state.settings.precision,
        "providers": app.state.model.all_active_providers,
        "runtime": runtime_identity(),
    }


def encode_mask_overlay(image: Image.Image, mask, index: int) -> str:
    """Encode the original image with a colored mask blended over it."""
    original = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    overlay = original.copy()
    selected = mask.astype(bool)
    color = np.asarray(MASK_COLORS_BGR[index % len(MASK_COLORS_BGR)])
    overlay[selected] = (
        0.55 * original[selected] + 0.45 * color
    ).astype(np.uint8)
    success, encoded = cv2.imencode(".png", overlay)
    if not success:
        raise RuntimeError("failed to encode output mask")
    return base64.b64encode(encoded).decode("ascii")


def run_inference(
    image: Image.Image, prompt: str, confidence: float, include_masks: bool
) -> dict[str, object]:
    model = app.state.model
    with app.state.inference_lock:
        previous_confidence = model.conf
        model.conf = confidence
        try:
            started = time.perf_counter()
            result = model.predict(image, prompt, return_timing=True)
            result["timing_ms"]["total"] = (time.perf_counter() - started) * 1000
        finally:
            model.conf = previous_confidence

    response: dict[str, object] = {
        "prompt": prompt,
        "count": len(result["scores"]),
        "scores": [float(score) for score in result["scores"]],
        "boxes_xyxy": result["boxes"].round(3).tolist(),
        "timing_ms": {
            name: round(float(value), 3)
            for name, value in result["timing_ms"].items()
        },
    }
    if include_masks:
        response["masks_png_base64"] = [
            encode_mask_overlay(image, mask, index)
            for index, mask in enumerate(result["masks"])
        ]
    return response


@app.post("/v1/segment")
async def segment(
    image: UploadFile = File(...),
    prompt: str = Form(..., min_length=1, max_length=256),
    confidence: float = Form(0.5, ge=0.0, le=1.0),
    include_masks: bool = Form(True),
) -> dict[str, object]:
    normalized_prompt = prompt.strip()
    if not normalized_prompt:
        raise HTTPException(status_code=422, detail="prompt must not be blank")

    maximum = app.state.settings.max_upload_mb * 1024 * 1024
    try:
        payload = await image.read(maximum + 1)
    finally:
        await image.close()
    if len(payload) > maximum:
        raise HTTPException(status_code=413, detail="image exceeds upload limit")
    try:
        with Image.open(io.BytesIO(payload)) as opened:
            width, height = opened.size
            if width * height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=413, detail="decoded image dimensions are too large"
                )
            opened.load()
            loaded = opened.convert("RGB")
    except HTTPException:
        raise
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="invalid image") from exc

    try:
        return await asyncio.to_thread(
            run_inference, loaded, normalized_prompt, confidence, include_masks
        )
    except Exception:
        LOGGER.exception("inference failed")
        raise HTTPException(status_code=500, detail="inference failed")
