"""
FastAPI microservice for Ed-Watch LMS AI Video Verification.

Run standalone:
  proctoring_repos/.venvs/ai_service/Scripts/uvicorn.exe ai_verification_service.app:app --host 127.0.0.1 --port 8095
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .adapters import ProctoringPipelineAdapter, decode_image_base64

_pipeline: Optional[ProctoringPipelineAdapter] = None


def get_pipeline() -> ProctoringPipelineAdapter:
    global _pipeline
    if _pipeline is None:
        liveness_threshold = float(os.environ.get("PROCTORING_LIVENESS_THRESHOLD", "0.50"))
        identity_threshold = float(os.environ.get("PROCTORING_IDENTITY_THRESHOLD", "0.363"))
        _pipeline = ProctoringPipelineAdapter(
            liveness_threshold=liveness_threshold,
            identity_threshold=identity_threshold,
        )
    return _pipeline


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_pipeline()
    yield


app = FastAPI(
    title="Ed-Watch AI Video Verification Service",
    version="1.0.0",
    lifespan=lifespan,
)


class ExtractEmbeddingRequest(BaseModel):
    image_base64: str = Field(..., min_length=1)


class ExtractEmbeddingResponse(BaseModel):
    ok: bool
    embedding: Optional[list[float]] = None
    error: str = ""


class VerifyRequest(BaseModel):
    image_base64: str = Field(..., min_length=1)
    reference_embedding: Optional[list[float]] = None
    check_liveness: bool = True
    check_identity: bool = True
    check_gaze_pose: bool = True
    strict_gaze_pose: bool = False
    liveness_mode: str = "hybrid"
    motion_detected: bool = False


class VerifyResponse(BaseModel):
    status: str
    verified: bool
    face_count: int
    bbox: Optional[list[float]] = None
    is_live: Optional[bool] = None
    liveness_score: Optional[float] = None
    blink_score: Optional[float] = None
    identity_matched: Optional[bool] = None
    similarity_score: Optional[float] = None
    head_pose_warning: Optional[str] = None
    eye_gaze_warning: Optional[str] = None
    reason: str = ""


@app.get("/", response_class=HTMLResponse)
@app.get("/dev-sandbox", response_class=HTMLResponse)
def dev_sandbox():
    html_path = Path(__file__).resolve().parent / "dev_sandbox.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/health")
def health():
    pipeline = get_pipeline()
    return {
        "status": "ok",
        "components": {
            "face_detection": "VijayDayakaran/blaze_face_short_range.tflite",
            "head_pose_and_gaze": "VijayDayakaran/face_landmarker.task"
            if pipeline.face_landmarker is not None
            else "unavailable",
            "liveness": "Faceplugin-Open-Source-Liveness/MobileNetV2",
            "face_identity": "OpenCV-Zoo/YuNet+SFace",
        },
    }


@app.post("/api/v1/extract-embedding", response_model=ExtractEmbeddingResponse)
def extract_embedding(payload: ExtractEmbeddingRequest):
    img = decode_image_base64(payload.image_base64)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid or unreadable image.")
    pipeline = get_pipeline()
    emb, err = pipeline.extract_embedding(img)
    if err:
        return ExtractEmbeddingResponse(ok=False, embedding=None, error=err)
    return ExtractEmbeddingResponse(ok=True, embedding=emb, error="")


@app.post("/api/v1/verify", response_model=VerifyResponse)
def verify(payload: VerifyRequest):
    img = decode_image_base64(payload.image_base64)
    if img is None:
        return VerifyResponse(
            status="TECHNICAL_ERROR",
            verified=False,
            face_count=0,
            reason="Invalid or undecodable image payload.",
        )
    pipeline = get_pipeline()
    result = pipeline.verify_frame(
        image_bgr=img,
        reference_embedding=payload.reference_embedding,
        check_liveness=payload.check_liveness,
        check_identity=payload.check_identity,
        check_gaze_pose=payload.check_gaze_pose,
        strict_gaze_pose=payload.strict_gaze_pose,
        liveness_mode=payload.liveness_mode,
        motion_detected=payload.motion_detected,
    )
    return VerifyResponse(**asdict(result))
