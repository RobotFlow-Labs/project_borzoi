"""FastAPI serving surface for BORZOI.

Exposes three endpoints:

- ``GET /health``   — liveness, always 200 if the process is up
- ``GET /ready``    — readiness, 200 only when config loaded and tensors allocated
- ``POST /predict`` — run a single tri-modal frame through the inference runtime

The serving layer is intentionally self-contained: it does not assume the
MM-UAV dataset is present on disk. If the yolo26 checkpoint is missing the
runtime stays in dry-run mode, detections return empty, and the service still
responds 200 so health checks pass during CI.
"""

from __future__ import annotations

import base64
import binascii
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from .config import BorzoiConfig, load_config
from .inference import FrameOutput, InferenceRuntime


class PredictRequest(BaseModel):
    rgb_png_base64: str = Field(..., description="Base64-encoded PNG for the RGB frame")
    ir_png_base64: str = Field(..., description="Base64-encoded PNG for the IR frame")
    event_png_base64: str | None = None
    frame_index: int = 0


class HealthResponse(BaseModel):
    status: str
    backend: str
    dry_run: bool
    version: str


class PredictResponse(BaseModel):
    frame_index: int
    rgb_detections: list[dict[str, Any]]
    ir_detections: list[dict[str, Any]]
    tracks: list[dict[str, Any]]


def _decode_png(payload: str) -> np.ndarray:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail="opencv missing") from exc
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"invalid base64: {exc}") from exc
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise HTTPException(status_code=400, detail="could not decode image")
    return img


def _frame_output_payload(output: FrameOutput) -> dict[str, Any]:
    return {
        "frame_index": output.frame_index,
        "rgb_detections": [asdict(det) for det in output.detections.rgb],
        "ir_detections": [asdict(det) for det in output.detections.ir],
        "tracks": [
            {
                "track_id": t.track_id,
                "last_box": list(t.last_box),
                "last_score": t.last_score,
                "hits": t.hits,
                "age": t.age,
            }
            for t in output.tracks
        ],
    }


def create_app(config: BorzoiConfig | None = None, weights_root: Path | None = None) -> FastAPI:
    app = FastAPI(title="ANIMA BORZOI", version="0.3.0")
    config = config or load_config()
    runtime = InferenceRuntime.build(config, weights_root=weights_root)

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            backend=runtime.device.backend,
            dry_run=runtime.detector.dry_run,
            version="0.3.0",
        )

    @app.get("/ready", response_model=HealthResponse)
    def ready(response: Response) -> HealthResponse:
        # Ready is stricter than health: we only report ready when a real
        # detector checkpoint is loaded. Dry-run mode returns 503 so upstream
        # load balancers can keep the pod out of rotation until weights land.
        if runtime.detector.dry_run:
            response.status_code = 503
            return HealthResponse(
                status="degraded:dry-run",
                backend=runtime.device.backend,
                dry_run=True,
                version="0.3.0",
            )
        return HealthResponse(
            status="ready",
            backend=runtime.device.backend,
            dry_run=False,
            version="0.3.0",
        )

    @app.post("/predict", response_model=PredictResponse)
    def predict(request: PredictRequest) -> PredictResponse:
        rgb = _decode_png(request.rgb_png_base64)
        ir = _decode_png(request.ir_png_base64)
        event = _decode_png(request.event_png_base64) if request.event_png_base64 else None
        output = runtime.step(
            frame_index=request.frame_index,
            rgb=rgb,
            ir=ir,
            event=event,
        )
        return PredictResponse(**_frame_output_payload(output))

    return app


def get_app() -> FastAPI:
    """Lazy factory for ASGI deployments.

    Module-level instantiation was removed to keep test collection and
    unrelated imports cheap. ASGI runners should point at
    ``anima_borzoi.api:get_app`` instead of ``:app``.
    """

    return create_app()
