"""
FastAPI microservice for Ed-Watch LMS AI Video Verification.

Run standalone:
  proctoring_repos/.venvs/ai_service/Scripts/uvicorn.exe ai_verification_service.app:app --host 127.0.0.1 --port 8095
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import math
import os
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator

from .adapters import ProctoringPipelineAdapter, decode_image_base64
from .audit_log import RedactableAuditLog
from .redbench import run_redbench
from .watch_integrity import WatchIntegrityStore

_watch_store = WatchIntegrityStore()
_audit_log = RedactableAuditLog()

logger = logging.getLogger(__name__)
MAX_IMAGE_BASE64_LEN = 5_000_000
SIGNATURE_MAX_SKEW_SECONDS = 60


def _get_shared_secret() -> str:
    return os.environ.get("AI_SERVICE_SHARED_SECRET", "").strip()


def _is_prod_env() -> bool:
    return os.environ.get("AI_SERVICE_ENV", "dev").strip().lower() == "prod"


def _is_sandbox_enabled() -> bool:
    raw = os.environ.get("AI_SANDBOX_ENABLED")
    if raw is not None:
        return raw.strip().lower() in ("1", "true", "yes")
    return not _is_prod_env()


async def verify_service_hmac(request: Request) -> None:
    """
    Verify HMAC-SHA256 service-to-service signature when AI_SERVICE_SHARED_SECRET is set.
    Header contract:
      X-AI-Service-Timestamp: Unix epoch seconds (int)
      X-AI-Service-Signature: hex(HMAC-SHA256(secret, f"{ts}.{raw_body}"))
    """
    secret = _get_shared_secret()
    if not secret:
        if _is_prod_env():
            raise HTTPException(
                status_code=503,
                detail="AI service authentication misconfigured.",
            )
        return

    ts_header = request.headers.get("X-AI-Service-Timestamp", "").strip()
    sig_header = request.headers.get("X-AI-Service-Signature", "").strip()
    if not ts_header or not sig_header:
        raise HTTPException(status_code=401, detail="Missing service authentication headers.")

    try:
        ts_val = int(ts_header)
    except ValueError:
        raise HTTPException(status_code=401, detail="Invalid service timestamp header.")

    if abs(int(time.time()) - ts_val) > SIGNATURE_MAX_SKEW_SECONDS:
        raise HTTPException(status_code=401, detail="Expired service request timestamp.")

    raw_body = await request.body()
    expected = hmac.new(
        secret.encode("utf-8"),
        ts_header.encode("utf-8") + b"." + raw_body,
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(expected, sig_header):
        raise HTTPException(status_code=401, detail="Invalid service signature.")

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
    if _is_prod_env() and not _get_shared_secret():
        raise RuntimeError("AI_SERVICE_SHARED_SECRET must be set when AI_SERVICE_ENV=prod.")
    get_pipeline()
    yield


app = FastAPI(
    title="Ed-Watch AI Video Verification Service",
    version="1.0.0",
    lifespan=lifespan,
)


class ExtractEmbeddingRequest(BaseModel):
    image_base64: str = Field(..., min_length=1, max_length=MAX_IMAGE_BASE64_LEN)


class ExtractEmbeddingResponse(BaseModel):
    ok: bool
    embedding: Optional[list[float]] = None
    error: str = ""


class EnrollCalibratedRequest(BaseModel):
    frames_base64: list[str] = Field(..., min_length=3, max_length=5)
    pose_labels: Optional[list[str]] = None
    session_id: Optional[str] = Field(default=None, max_length=128)


class EnrollStepCheckRequest(BaseModel):
    image_base64: str = Field(..., min_length=1, max_length=MAX_IMAGE_BASE64_LEN)
    target_pose: str = Field(..., pattern="^(front|side_1|side_2)$")
    front_yaw_deg: float = 0.0
    first_side_sign: Optional[int] = None


class VerifyRequest(BaseModel):
    image_base64: str = Field(..., min_length=1, max_length=MAX_IMAGE_BASE64_LEN)
    reference_embedding: Optional[list[float]] = None
    check_liveness: bool = True
    check_identity: bool = True
    check_gaze_pose: bool = True
    strict_gaze_pose: bool = False
    liveness_mode: str = "passive"
    motion_detected: bool = False
    session_id: Optional[str] = Field(default=None, max_length=128)
    camera_meta: Optional[dict] = None

    @field_validator("reference_embedding")
    @classmethod
    def validate_reference_embedding(cls, v: Optional[list[float]]) -> Optional[list[float]]:
        if v is None:
            return None
        if len(v) != 128:
            raise ValueError("reference_embedding must have exactly 128 float values.")
        if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in v):
            raise ValueError("reference_embedding must contain only finite numbers.")
        return v


class ReadinessRequest(BaseModel):
    frames_base64: list[str] = Field(..., min_length=1, max_length=5)
    camera_meta: Optional[dict] = None


class VerifyBurstRequest(BaseModel):
    frames_base64: list[str] = Field(..., min_length=2, max_length=6)
    reference_embedding: Optional[list[float]] = None
    check_liveness: bool = True
    check_identity: bool = True
    check_gaze_pose: bool = True
    session_id: Optional[str] = Field(default=None, max_length=128)
    challenge_direction: Optional[str] = Field(default=None, pattern="^(left|right)$")
    camera_meta: Optional[dict] = None

    @field_validator("reference_embedding")
    @classmethod
    def validate_reference_embedding(cls, v: Optional[list[float]]) -> Optional[list[float]]:
        if v is None:
            return None
        if len(v) != 128:
            raise ValueError("reference_embedding must have exactly 128 float values.")
        if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in v):
            raise ValueError("reference_embedding must contain only finite numbers.")
        return v


class SessionResetRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)


class WatchLeaseAcquireRequest(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=128)
    video_id: str = Field(..., min_length=1, max_length=128)
    client_tab_id: str = Field(..., min_length=1, max_length=128)


class WatchHeartbeatRequest(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=128)
    video_id: str = Field(..., min_length=1, max_length=128)
    lease_epoch: int = Field(..., ge=1)
    position_seconds: float = Field(..., ge=0.0)
    duration_seconds: float = Field(default=0.0, ge=0.0)
    playback_rate: float = Field(default=1.0, ge=0.1, le=16.0)
    client_wall_delta_ms: Optional[float] = Field(default=None, ge=0.0)
    raf_hz: Optional[float] = Field(default=None, ge=0.0)
    tab_visible: bool = True
    window_focused: bool = True
    io_visible: Optional[bool] = None
    proctoring_status: str = Field(default="VERIFIED", max_length=40)
    session_id: Optional[str] = Field(default=None, max_length=128)


class WatchResetRequest(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=128)
    video_id: str = Field(..., min_length=1, max_length=128)


class AuditPurgeRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)


class AuditVerifyProofRequest(BaseModel):
    bundle: dict


class CalibrateDecisionRequest(BaseModel):
    stratum: str = Field(..., pattern="^(CLEAN_HIGH|MODERATE_QUALITY|LOW_LIGHT_OR_BLUR)$")
    liveness_scores: Optional[list[float]] = None
    identity_distances: Optional[list[float]] = None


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
    pose_3d: Optional[dict] = None
    gaze_scores: Optional[dict] = None
    quality_metrics: Optional[dict] = None
    temporal_signals: Optional[dict] = None
    burst_motion: Optional[dict] = None
    decision_meta: Optional[dict] = None


@app.get("/", response_class=HTMLResponse)
@app.get("/dev-sandbox", response_class=HTMLResponse)
def dev_sandbox():
    if not _is_sandbox_enabled():
        raise HTTPException(status_code=404, detail="Not found.")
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


@app.post(
    "/api/v1/extract-embedding",
    response_model=ExtractEmbeddingResponse,
    dependencies=[Depends(verify_service_hmac)],
)
def extract_embedding(payload: ExtractEmbeddingRequest):
    img = decode_image_base64(payload.image_base64)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid or unreadable image.")
    pipeline = get_pipeline()
    try:
        emb, err = pipeline.extract_embedding(img)
    except Exception as exc:
        logger.warning("extract_embedding inference error: %s", type(exc).__name__)
        return ExtractEmbeddingResponse(ok=False, embedding=None, error="TECHNICAL_ERROR")
    if err:
        return ExtractEmbeddingResponse(ok=False, embedding=None, error=err)
    return ExtractEmbeddingResponse(ok=True, embedding=emb, error="")


@app.post(
    "/api/v1/enroll-step-check",
    dependencies=[Depends(verify_service_hmac)],
)
def enroll_step_check(payload: EnrollStepCheckRequest):
    img = decode_image_base64(payload.image_base64)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid or unreadable image.")
    pipeline = get_pipeline()
    return pipeline.check_enrollment_step(
        image_bgr=img,
        target_pose=payload.target_pose,
        front_yaw_deg=payload.front_yaw_deg,
        first_side_sign=payload.first_side_sign,
    )


@app.post(
    "/api/v1/enroll-calibrated",
    dependencies=[Depends(verify_service_hmac)],
)
def enroll_calibrated(payload: EnrollCalibratedRequest):
    frames = []
    for b64 in payload.frames_base64:
        if len(b64) > MAX_IMAGE_BASE64_LEN:
            raise HTTPException(status_code=413, detail="Frame payload too large.")
        img = decode_image_base64(b64)
        if img is not None:
            frames.append(img)
    if len(frames) < 3:
        raise HTTPException(
            status_code=400,
            detail="At least 3 decodable angle frames (front, left, right) are required.",
        )
    pipeline = get_pipeline()
    try:
        return pipeline.enroll_calibrated(
            frames,
            pose_labels=payload.pose_labels,
            session_id=payload.session_id,
        )
    except Exception as exc:
        logger.warning("enroll_calibrated inference error: %s", type(exc).__name__)
        return {
            "ok": False,
            "embedding": None,
            "issues": ["TECHNICAL_ERROR"],
            "angles": [],
            "reason": "Internal calibration error.",
        }


@app.post(
    "/api/v1/verify",
    response_model=VerifyResponse,
    dependencies=[Depends(verify_service_hmac)],
)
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
    try:
        result = pipeline.verify_frame(
            image_bgr=img,
            reference_embedding=payload.reference_embedding,
            check_liveness=payload.check_liveness,
            check_identity=payload.check_identity,
            check_gaze_pose=payload.check_gaze_pose,
            strict_gaze_pose=payload.strict_gaze_pose,
            liveness_mode=payload.liveness_mode,
            motion_detected=payload.motion_detected,
            session_id=payload.session_id,
            camera_meta=payload.camera_meta,
        )
    except Exception as exc:
        logger.warning("verify inference error: %s", type(exc).__name__)
        return VerifyResponse(
            status="TECHNICAL_ERROR",
            verified=False,
            face_count=0,
            reason="Internal verification error.",
        )
    if payload.session_id:
        dm = result.decision_meta or {}
        is_flagged = bool(dm.get("is_punitive")) or result.status in (
            "SPOOF_DETECTED",
            "IDENTITY_MISMATCH",
            "MULTIPLE_FACES",
        )
        _audit_log.append_window(
            session_id=payload.session_id,
            event_type="verify",
            verdict=result.status,
            is_flagged=is_flagged,
            metadata={
                "verified": result.verified,
                "liveness_score": result.liveness_score,
                "similarity_score": result.similarity_score,
                "stratum": dm.get("stratum"),
                "root_cause": dm.get("causal_root_cause"),
            },
        )
    return VerifyResponse(**asdict(result))


@app.post(
    "/api/v1/readiness",
    dependencies=[Depends(verify_service_hmac)],
)
def camera_readiness(payload: ReadinessRequest):
    frames = []
    for b64 in payload.frames_base64:
        if len(b64) > MAX_IMAGE_BASE64_LEN:
            raise HTTPException(status_code=413, detail="Frame payload too large.")
        img = decode_image_base64(b64)
        if img is not None:
            frames.append(img)
    if not frames:
        raise HTTPException(status_code=400, detail="No decodable frames provided.")
    pipeline = get_pipeline()
    return pipeline.check_readiness(frames, camera_meta=payload.camera_meta)


@app.post(
    "/api/v1/verify-burst",
    response_model=VerifyResponse,
    dependencies=[Depends(verify_service_hmac)],
)
def verify_burst(payload: VerifyBurstRequest):
    frames = []
    for b64 in payload.frames_base64:
        if len(b64) > MAX_IMAGE_BASE64_LEN:
            raise HTTPException(status_code=413, detail="Frame payload too large.")
        img = decode_image_base64(b64)
        if img is not None:
            frames.append(img)
    if len(frames) < 2:
        return VerifyResponse(
            status="TECHNICAL_ERROR",
            verified=False,
            face_count=0,
            reason="At least 2 decodable frames are required for burst verification.",
        )
    pipeline = get_pipeline()
    try:
        result = pipeline.verify_burst(
            frames_bgr=frames,
            reference_embedding=payload.reference_embedding,
            check_liveness=payload.check_liveness,
            check_identity=payload.check_identity,
            check_gaze_pose=payload.check_gaze_pose,
            session_id=payload.session_id,
            challenge_direction=payload.challenge_direction,
            camera_meta=payload.camera_meta,
        )
    except Exception as exc:
        logger.warning("verify_burst inference error: %s", type(exc).__name__)
        return VerifyResponse(
            status="TECHNICAL_ERROR",
            verified=False,
            face_count=0,
            reason="Internal burst verification error.",
        )
    if payload.session_id:
        dm = result.decision_meta or {}
        bm = result.burst_motion or {}
        is_flagged = (
            bool(dm.get("is_punitive"))
            or result.status in ("SPOOF_DETECTED", "IDENTITY_MISMATCH", "MULTIPLE_FACES")
            or bool(bm.get("flags"))
        )
        _audit_log.append_window(
            session_id=payload.session_id,
            event_type="verify_burst",
            verdict=result.status,
            is_flagged=is_flagged,
            metadata={
                "verified": result.verified,
                "burst_flags": bm.get("flags", []),
                "challenge_passed": bm.get("challenge_passed"),
            },
        )
    return VerifyResponse(**asdict(result))


@app.post(
    "/api/v1/session/reset",
    dependencies=[Depends(verify_service_hmac)],
)
def reset_session_memory(payload: SessionResetRequest):
    pipeline = get_pipeline()
    pipeline.session_memory.reset(payload.session_id)
    pipeline.decision_brain.reset_session(payload.session_id)
    _audit_log.reset_session(payload.session_id)
    return {"ok": True, "session_id": payload.session_id}


@app.post(
    "/api/v1/decision/calibrate",
    dependencies=[Depends(verify_service_hmac)],
)
def calibrate_decision_brain(payload: CalibrateDecisionRequest):
    pipeline = get_pipeline()
    return pipeline.decision_brain.calibrate_stratum(
        stratum=payload.stratum,
        liveness_scores=payload.liveness_scores,
        identity_distances=payload.identity_distances,
    )


@app.post(
    "/api/v1/watch/lease/acquire",
    dependencies=[Depends(verify_service_hmac)],
)
def watch_acquire_lease(payload: WatchLeaseAcquireRequest):
    lease = _watch_store.acquire_lease(
        user_id=payload.user_id,
        video_id=payload.video_id,
        client_tab_id=payload.client_tab_id,
    )
    return {
        "user_id": lease.user_id,
        "video_id": lease.video_id,
        "lease_epoch": lease.lease_epoch,
        "expires_in": _watch_store.lease_ttl_seconds,
    }


@app.post(
    "/api/v1/watch/heartbeat",
    dependencies=[Depends(verify_service_hmac)],
)
def watch_heartbeat(payload: WatchHeartbeatRequest):
    outcome = _watch_store.record_heartbeat(
        user_id=payload.user_id,
        video_id=payload.video_id,
        lease_epoch=payload.lease_epoch,
        position_seconds=payload.position_seconds,
        duration_seconds=payload.duration_seconds,
        playback_rate=payload.playback_rate,
        client_wall_delta_ms=payload.client_wall_delta_ms,
        raf_hz=payload.raf_hz,
        tab_visible=payload.tab_visible,
        window_focused=payload.window_focused,
        io_visible=payload.io_visible,
        proctoring_status=payload.proctoring_status,
    )
    audit_sid = payload.session_id or f"watch:{payload.user_id}:{payload.video_id}"
    is_flagged = outcome.decision in ("SKIPPED", "CLOCK_ANOMALY", "LEASE_SUPERSEDED")
    _audit_log.append_window(
        session_id=audit_sid,
        event_type="watch_heartbeat",
        verdict=outcome.decision,
        is_flagged=is_flagged,
        metadata={
            "accepted": outcome.accepted,
            "position_seconds": outcome.last_position_seconds,
            "verified_seconds": outcome.verified_seconds,
            "clock_anomalies": outcome.clock_anomalies,
            "reason": outcome.reason,
        },
    )
    return JSONResponse(status_code=outcome.http_status, content=asdict(outcome))


@app.get(
    "/api/v1/watch/state",
    dependencies=[Depends(verify_service_hmac)],
)
def watch_get_state(
    user_id: str = Query(..., min_length=1, max_length=128),
    video_id: str = Query(..., min_length=1, max_length=128),
):
    return _watch_store.get_state(user_id=user_id, video_id=video_id)


@app.post(
    "/api/v1/watch/reset",
    dependencies=[Depends(verify_service_hmac)],
)
def watch_reset(payload: WatchResetRequest):
    _watch_store.reset(user_id=payload.user_id, video_id=payload.video_id)
    return {"ok": True, "user_id": payload.user_id, "video_id": payload.video_id}


@app.get(
    "/api/v1/audit/tree",
    dependencies=[Depends(verify_service_hmac)],
)
def audit_get_tree(session_id: str = Query(..., min_length=1, max_length=128)):
    return _audit_log.get_tree_summary(session_id)


@app.get(
    "/api/v1/audit/proof",
    dependencies=[Depends(verify_service_hmac)],
)
def audit_export_proof(
    session_id: str = Query(..., min_length=1, max_length=128),
    leaf_index: int = Query(..., ge=0),
):
    try:
        return _audit_log.export_dispute_proof(session_id=session_id, leaf_index=leaf_index)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except PermissionError as exc:
        raise HTTPException(status_code=410, detail=str(exc))


@app.post(
    "/api/v1/audit/verify-proof",
    dependencies=[Depends(verify_service_hmac)],
)
def audit_verify_proof(payload: AuditVerifyProofRequest):
    return _audit_log.verify_proof(payload.bundle)


@app.post(
    "/api/v1/audit/purge-benign",
    dependencies=[Depends(verify_service_hmac)],
)
def audit_purge_benign(payload: AuditPurgeRequest):
    return _audit_log.purge_benign_windows(payload.session_id)


@app.post(
    "/api/v1/redbench/run",
    dependencies=[Depends(verify_service_hmac)],
)
def redbench_run():
    if not _is_sandbox_enabled():
        raise HTTPException(status_code=404, detail="Not found.")
    return run_redbench()
