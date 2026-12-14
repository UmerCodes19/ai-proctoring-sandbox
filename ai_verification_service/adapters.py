"""
Adapters wrapping the cloned third-party open-source proctoring repositories.

Provenance (all third-party code remains unmodified in proctoring_repos/):
  1. proctoring_repos/Faceplugin-Open-Source-Liveness/
     - liveness_detector.py (LivenessDetector, LivenessResult)
     - weights/liveness.hdf5 (MobileNetV2 anti-spoofing weights, MIT-0)
  2. proctoring_repos/VijayDayakaran-AI-Proctoring-System/
     - blaze_face_short_range.tflite (MediaPipe FaceDetector)
     - face_landmarker.task (MediaPipe FaceLandmarker)
     - multiple_face_detection.py (check_multiple_faces)
     - head_pose_estimation.py (estimate_head_pose)
     - eye_tracker.py (track_eye)
  3. OpenCV Zoo (gap-fill for 1:1 Face Identity Matching, missing from all 5 repos):
     - face_detection_yunet_2023mar.onnx (MIT)
     - face_recognition_sface_2021dec.onnx (Apache-2.0)
"""

from __future__ import annotations

import base64
import logging
import os
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

from .burst_motion import evaluate_burst_motion
from .camera_quality import compute_frame_diff_score, compute_quality_metrics
from .decision_brain import ConformalCausalBrain
from .pose_gaze import HeadPose3D, estimate_head_pose_3d, evaluate_both_eyes_gaze
from .session_memory import SessionMemoryStore

logger = logging.getLogger(__name__)

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("KERAS_HOME", str(WORKSPACE_ROOT / "scratch" / "keras_home"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

PROCTORING_REPOS_DIR = WORKSPACE_ROOT / "proctoring_repos"
FACEPLUGIN_DIR = PROCTORING_REPOS_DIR / "Faceplugin-Open-Source-Liveness"
VIJAY_DIR = PROCTORING_REPOS_DIR / "VijayDayakaran-AI-Proctoring-System"
SERVICE_MODELS_DIR = Path(__file__).resolve().parent / "models"

for _p in (str(FACEPLUGIN_DIR), str(VIJAY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cv2  # noqa: E402
import mediapipe as mp  # noqa: E402
import numpy as np  # noqa: E402
from mediapipe.tasks import python as mp_python  # noqa: E402
from mediapipe.tasks.python import vision as mp_vision  # noqa: E402

# Unmodified third-party imports
from liveness_detector import LivenessDetector  # noqa: E402
from multiple_face_detection import check_multiple_faces  # noqa: E402
from eye_tracker import track_eye  # noqa: E402


SFACE_COSINE_THRESHOLD = float(os.environ.get("SFACE_COSINE_THRESHOLD", "0.363"))


def _check_head_pose_clean(landmarks) -> Optional[str]:
    """
    Accurate head-turn check using MediaPipe 478-landmark geometry.
    Avoids the `angles * 360` degree-scaling bug in VijayDayakaran/head_pose_estimation.py.
    """
    nose = landmarks[1]
    left_cheek = landmarks[234]
    right_cheek = landmarks[454]
    forehead = landmarks[10]
    chin = landmarks[152]

    face_w = max(1e-5, abs(right_cheek.x - left_cheek.x))
    face_h = max(1e-5, abs(chin.y - forehead.y))

    horiz_ratio = (nose.x - left_cheek.x) / face_w
    if horiz_ratio < 0.25 or horiz_ratio > 0.75:
        return "Head Turned Away (Left/Right)"

    vert_ratio = (nose.y - forehead.y) / face_h
    if vert_ratio < 0.28 or vert_ratio > 0.82:
        return "Head Turned Away (Up/Down)"

    return None


def _get_blink_score(blendshapes) -> float:
    """Extract max eyeBlink score from MediaPipe FaceLandmarker blendshapes."""
    if not blendshapes:
        return 0.0
    scores = [
        c.score
        for c in blendshapes
        if c.category_name in ("eyeBlinkLeft", "eyeBlinkRight")
    ]
    return float(max(scores)) if scores else 0.0


def _crop_face_roi(image_bgr: np.ndarray, bb, margin: float = 0.20) -> np.ndarray:
    """Crop the detected face bounding box with padding; fallback to full frame if invalid."""
    h, w = image_bgr.shape[:2]
    pad_w = int(bb.width * margin)
    pad_h = int(bb.height * margin)
    x1 = max(0, int(bb.origin_x) - pad_w)
    y1 = max(0, int(bb.origin_y) - pad_h)
    x2 = min(w, int(bb.origin_x + bb.width) + pad_w)
    y2 = min(h, int(bb.origin_y + bb.height) + pad_h)
    if (x2 - x1) < 40 or (y2 - y1) < 40:
        return image_bgr
    return image_bgr[y1:y2, x1:x2]


def decode_image_base64(image_b64: str) -> Optional[np.ndarray]:
    """Decode a raw base64 or data-URI JPEG/PNG string into a BGR numpy array."""
    if not image_b64:
        return None
    if "," in image_b64 and image_b64.lstrip().startswith("data:"):
        image_b64 = image_b64.split(",", 1)[1]
    try:
        raw = base64.b64decode(image_b64, validate=True)
    except Exception:
        return None
    arr = np.frombuffer(raw, dtype=np.uint8)
    if arr.size == 0:
        return None
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


@dataclass
class PipelineResult:
    """Structured outcome of the combined AI proctoring verification pipeline."""

    status: str  # VERIFIED | NO_FACE | MULTIPLE_FACES | SPOOF_DETECTED | IDENTITY_MISMATCH | LOOKING_AWAY | TECHNICAL_ERROR
    verified: bool
    face_count: int
    bbox: Optional[list[float]] = None  # Normalized [x, y, w, h] in 0..1
    is_live: Optional[bool] = None
    liveness_score: Optional[float] = None
    blink_score: Optional[float] = None
    identity_matched: Optional[bool] = None
    similarity_score: Optional[float] = None
    head_pose_warning: Optional[str] = None
    eye_gaze_warning: Optional[str] = None
    reason: str = ""
    # Additive Phase 2 telemetry fields (all optional for full backward compatibility)
    pose_3d: Optional[dict] = None
    gaze_scores: Optional[dict] = None
    quality_metrics: Optional[dict] = None
    temporal_signals: Optional[dict] = None
    burst_motion: Optional[dict] = None
    decision_meta: Optional[dict] = None


class ProctoringPipelineAdapter:
    """
    Combines Faceplugin Open-Source Liveness, VijayDayakaran MediaPipe proctoring
    modules, and OpenCV SFace 1:1 face recognition into a single verification pipeline.
    """

    def __init__(
        self,
        liveness_threshold: float = 0.50,
        identity_threshold: float = SFACE_COSINE_THRESHOLD,
    ) -> None:
        self.liveness_threshold = liveness_threshold
        self.identity_threshold = identity_threshold
        self._inference_lock = threading.Lock()
        self.session_memory = SessionMemoryStore(ttl_seconds=3600)
        self.decision_brain = ConformalCausalBrain(target_alpha=0.05)
        self.crop_face_for_liveness = (
            os.environ.get("PROCTORING_LIVENESS_CROP_FACE", "true").lower() == "true"
        )

        # 1. Faceplugin Open-Source LivenessDetector (unmodified class & weights)
        weights_path = str(FACEPLUGIN_DIR / "weights" / "liveness.hdf5")
        self.liveness_detector = LivenessDetector(
            weights_path=weights_path,
            threshold=liveness_threshold,
        )

        # 2. VijayDayakaran MediaPipe FaceDetector (blaze_face_short_range.tflite)
        fd_model = str(VIJAY_DIR / "blaze_face_short_range.tflite")
        self.face_detector = mp_vision.FaceDetector.create_from_options(
            mp_vision.FaceDetectorOptions(
                base_options=mp_python.BaseOptions(model_asset_path=fd_model)
            )
        )

        # 3. VijayDayakaran MediaPipe FaceLandmarker (optional if face_landmarker.task exists)
        lm_model = VIJAY_DIR / "face_landmarker.task"
        self.face_landmarker = None
        if lm_model.is_file():
            self.face_landmarker = mp_vision.FaceLandmarker.create_from_options(
                mp_vision.FaceLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(lm_model)),
                    running_mode=mp_vision.RunningMode.IMAGE,
                    num_faces=2,
                    output_face_blendshapes=True,
                )
            )

        # 4. OpenCV Zoo YuNet + SFace for 1:1 Face Identity Matching
        yunet_path = str(SERVICE_MODELS_DIR / "face_detection_yunet_2023mar.onnx")
        sface_path = str(SERVICE_MODELS_DIR / "face_recognition_sface_2021dec.onnx")
        self.yunet = cv2.FaceDetectorYN.create(yunet_path, "", (320, 320), 0.6, 0.3, 5000)
        self.sface = cv2.FaceRecognizerSF.create(sface_path, "")

    def _extract_embedding_with_count(
        self, image_bgr: np.ndarray
    ) -> tuple[Optional[list[float]], str, int]:
        """
        Thread-safe YuNet + SFace extraction returning (embedding, error_code, detected_count).
        """
        h, w = image_bgr.shape[:2]
        with self._inference_lock:
            self.yunet.setInputSize((w, h))
            _, faces = self.yunet.detect(image_bgr)
            if faces is None or len(faces) == 0:
                return None, "NO_FACE", 0

            # Filter phantom/overlapping YuNet detections (e.g., headphone earcups or steep side-profiles)
            # while still strictly catching 2+ distinct real people in frame.
            if len(faces) > 1:
                ordered = sorted(faces, key=lambda f: float(f[-1]), reverse=True)
                primary = ordered[0]
                p_area = max(1.0, float(primary[2]) * float(primary[3]))
                distinct = [primary]
                for cand in ordered[1:]:
                    conf = float(cand[-1])
                    c_area = max(1.0, float(cand[2]) * float(cand[3]))
                    if conf < 0.72 or c_area < 0.15 * p_area:
                        continue
                    # Check IoU against already accepted faces
                    overlap = False
                    for kept in distinct:
                        ix1 = max(float(kept[0]), float(cand[0]))
                        iy1 = max(float(kept[1]), float(cand[1]))
                        ix2 = min(float(kept[0] + kept[2]), float(cand[0] + cand[2]))
                        iy2 = min(float(kept[1] + kept[3]), float(cand[1] + cand[3]))
                        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                        union = (float(kept[2]) * float(kept[3])) + c_area - inter
                        if union > 0 and (inter / union) >= 0.25:
                            overlap = True
                            break
                    if not overlap:
                        distinct.append(cand)
                faces = distinct

            if len(faces) > 1:
                return None, "MULTIPLE_FACES", int(len(faces))

            aligned = self.sface.alignCrop(image_bgr, faces[0])
            feat = self.sface.feature(aligned)
        embedding = feat.flatten().astype(float).tolist()
        return embedding, "", 1

    def extract_embedding(self, image_bgr: np.ndarray) -> tuple[Optional[list[float]], str]:
        """
        Detect a single face and extract its 128-d L2-normalized SFace embedding.
        Returns (embedding_list, error_code_if_any).
        """
        emb, err, _ = self._extract_embedding_with_count(image_bgr)
        return emb, err

    def match_embeddings(
        self, emb_a: list[float], emb_b: list[float]
    ) -> tuple[bool, float]:
        """Compute SFace cosine similarity between two 128-d embeddings."""
        vec_a = np.asarray(emb_a, dtype=np.float32).reshape(1, -1)
        vec_b = np.asarray(emb_b, dtype=np.float32).reshape(1, -1)
        score = float(
            self.sface.match(vec_a, vec_b, cv2.FaceRecognizerSF_FR_COSINE)
        )
        return score >= self.identity_threshold, score

    def verify_frame(
        self,
        image_bgr: np.ndarray,
        reference_embedding: Optional[list[float]] = None,
        check_liveness: bool = True,
        check_identity: bool = True,
        check_gaze_pose: bool = True,
        strict_gaze_pose: bool = False,
        liveness_mode: str = "passive",
        motion_detected: bool = False,
        session_id: Optional[str] = None,
        camera_meta: Optional[dict] = None,
    ) -> PipelineResult:
        """
        Run the full multi-stage verification pipeline on a single BGR frame.
        Runs all enabled stages so full telemetry (bbox, pose, liveness, identity)
        is always returned to the caller.
        """
        t0 = time.perf_counter()
        h, w = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Stage 1: Face Detection (VijayDayakaran blaze_face_short_range.tflite)
        with self._inference_lock:
            fd_res = self.face_detector.detect(mp_image)
        face_count = len(fd_res.detections)

        if face_count == 0:
            return PipelineResult(
                status="NO_FACE",
                verified=False,
                face_count=0,
                reason="No face detected in webcam frame.",
            )

        bb = fd_res.detections[0].bounding_box
        norm_bbox = [
            round(max(0.0, bb.origin_x / max(1, w)), 4),
            round(max(0.0, bb.origin_y / max(1, h)), 4),
            round(min(1.0, bb.width / max(1, w)), 4),
            round(min(1.0, bb.height / max(1, h)), 4),
        ]

        multi_warn = check_multiple_faces(face_count)
        if multi_warn is not None:
            return PipelineResult(
                status="MULTIPLE_FACES",
                verified=False,
                face_count=face_count,
                bbox=norm_bbox,
                reason=multi_warn,
            )

        # Stage 2: True 3D Head Pose (solvePnP), Both-Eyes Gaze & Blink (MediaPipe FaceLandmarker)
        head_pose_warning = None
        eye_gaze_warning = None
        blink_score = 0.0
        pose_3d_dict: Optional[dict] = None
        gaze_scores_dict: Optional[dict] = None
        parallax_ratio: Optional[float] = None
        if check_gaze_pose and self.face_landmarker is not None:
            with self._inference_lock:
                lm_res = self.face_landmarker.detect(mp_image)
            if lm_res.face_landmarks:
                lm_multi = check_multiple_faces(len(lm_res.face_landmarks))
                if lm_multi is not None:
                    return PipelineResult(
                        status="MULTIPLE_FACES",
                        verified=False,
                        face_count=len(lm_res.face_landmarks),
                        bbox=norm_bbox,
                        reason=lm_multi,
                    )
                pose_3d = estimate_head_pose_3d(lm_res.face_landmarks[0], w, h)
                pose_3d_dict = asdict(pose_3d)
                from .burst_motion import _nose_cheek_ratio
                parallax_ratio = _nose_cheek_ratio(lm_res.face_landmarks[0])
                head_pose_warning = pose_3d.warning or _check_head_pose_clean(
                    lm_res.face_landmarks[0]
                )
                if lm_res.face_blendshapes:
                    eye_gaze_warning, gaze_scores_dict = evaluate_both_eyes_gaze(
                        lm_res.face_blendshapes[0]
                    )
                    blink_score = _get_blink_score(lm_res.face_blendshapes[0])

        # Stage 2.5: Objective Image Quality Metrics (pure OpenCV, <3ms)
        quality = compute_quality_metrics(image_bgr, norm_bbox)
        quality_dict = asdict(quality)

        # Stage 3: Liveness / Anti-Spoofing (Faceplugin passive CNN; never trusts client motion_detected)
        is_live: Optional[bool] = None
        liveness_score: Optional[float] = None
        if check_liveness:
            liveness_input = (
                _crop_face_roi(image_bgr, bb) if self.crop_face_for_liveness else image_bgr
            )
            with self._inference_lock:
                live_res = self.liveness_detector.predict(liveness_input)
            liveness_score = float(live_res.score)
            passive_live = bool(live_res.is_live)
            # Client-supplied motion_detected is untrusted and ignored;
            # server-verified multi-frame motion is introduced in Phase 2.
            is_live = passive_live

        # Stage 4: 1:1 Face Identity Matching (OpenCV Zoo YuNet + SFace)
        identity_matched: Optional[bool] = None
        similarity_score: Optional[float] = None
        probe_emb: Optional[list[float]] = None
        if check_identity and reference_embedding is not None:
            probe_emb, emb_err, yunet_count = self._extract_embedding_with_count(image_bgr)
            if emb_err == "" and probe_emb is not None:
                identity_matched, similarity_score = self.match_embeddings(
                    reference_embedding, probe_emb
                )
            elif emb_err == "MULTIPLE_FACES":
                return PipelineResult(
                    status="MULTIPLE_FACES",
                    verified=False,
                    face_count=max(face_count, yunet_count),
                    bbox=norm_bbox,
                    is_live=is_live,
                    liveness_score=liveness_score,
                    blink_score=blink_score,
                    pose_3d=pose_3d_dict,
                    gaze_scores=gaze_scores_dict,
                    quality_metrics=quality_dict,
                    reason="Multiple faces detected during identity matching.",
                )
            else:
                # Fail closed (non-punitive TECHNICAL_ERROR) instead of fail-open VERIFIED
                logger.info(
                    "verify_frame stage4 alignment_failed err=%s elapsed_ms=%.1f",
                    emb_err,
                    (time.perf_counter() - t0) * 1000.0,
                )
                return PipelineResult(
                    status="TECHNICAL_ERROR",
                    verified=False,
                    face_count=face_count,
                    bbox=norm_bbox,
                    is_live=is_live,
                    liveness_score=liveness_score,
                    blink_score=blink_score,
                    identity_matched=None,
                    similarity_score=None,
                    head_pose_warning=head_pose_warning,
                    eye_gaze_warning=eye_gaze_warning,
                    pose_3d=pose_3d_dict,
                    gaze_scores=gaze_scores_dict,
                    quality_metrics=quality_dict,
                    reason="Face detected but identity alignment failed; please adjust lighting or framing.",
                )

        # Stage 4.5: Session Temporal Forensics (Replay loop, Identity Drift, Scene Continuity, Virtual Cam, 3D Temporal Liveness)
        temporal_dict: Optional[dict] = None
        temporal_3d_recovered = False
        if session_id:
            temporal = self.session_memory.evaluate_and_update(
                session_id=session_id,
                image_bgr=image_bgr,
                norm_bbox=norm_bbox,
                probe_embedding=probe_emb,
                enroll_similarity=similarity_score,
                quality_ok=quality.quality_ok,
                camera_meta=camera_meta,
                yaw_deg=pose_3d_dict["yaw_deg"] if pose_3d_dict else None,
                pitch_deg=pose_3d_dict["pitch_deg"] if pose_3d_dict else None,
                parallax_ratio=parallax_ratio,
                blink_score=blink_score,
                gaze_scores=gaze_scores_dict,
            )
            temporal_dict = asdict(temporal)
            # Continuous Multimodal Liveness Fusion:
            # If single-frame passive CNN misfires (e.g., eyeglass glare or DroidCam compression),
            # server-verified rolling 3D temporal liveness + 1:1 identity match + zero replay loop
            # safely confirms live human presence without allowing photos/screens/loops/impostors.
            static_photo_spoof = False
            if (
                check_liveness
                and temporal.static_face_suspected
                and (
                    (liveness_score is not None and liveness_score >= 0.35)
                    or temporal.consecutive_static_face_frames >= 6
                    or temporal.scene_shift_detected
                )
            ):
                is_live = False
                static_photo_spoof = True
            elif (
                check_liveness
                and is_live is True
                and not temporal.replay_loop_detected
                and not temporal.identity_step_swap_suspected
                and not temporal.scene_shift_detected
                and not temporal.static_face_suspected
            ):
                self.session_memory.mark_3d_live(session_id)
            elif (
                check_liveness
                and is_live is False
                and (liveness_score is None or liveness_score < 0.82)
                and temporal.temporal_3d_live
                and not temporal.replay_loop_detected
                and not temporal.identity_step_swap_suspected
                and not temporal.scene_shift_detected
                and not temporal.static_face_suspected
                and (not check_identity or reference_embedding is None or identity_matched is True)
            ):
                is_live = True
                temporal_3d_recovered = True

        # Final Verdict (all telemetry populated above) + Phase 4 Conformal-Causal Decision Brain
        if check_liveness and is_live is False:
            raw_status = "SPOOF_DETECTED"
            raw_verified = False
            if session_id and static_photo_spoof:
                raw_reason = "Static / planar face photo detected (no facial micro-motion or blink)."
            else:
                raw_reason = f"Presentation attack / spoof detected (CNN score={liveness_score:.4f})."
        elif check_identity and reference_embedding is not None and identity_matched is False:
            raw_status = "IDENTITY_MISMATCH"
            raw_verified = False
            raw_reason = f"Face identity mismatch (similarity={similarity_score:.4f})."
        elif strict_gaze_pose and (head_pose_warning or eye_gaze_warning):
            raw_status = "LOOKING_AWAY"
            raw_verified = False
            raw_reason = head_pose_warning or eye_gaze_warning or "Looking away"
        elif check_identity and reference_embedding is None:
            raw_status = "ENROLLMENT_REQUIRED"
            raw_verified = False
            raw_reason = "Face enrollment required before identity can be verified."
        else:
            raw_status = "VERIFIED"
            raw_verified = True
            raw_reason = (
                "Verified via continuous 3D temporal liveness (glare/compression compensated)."
                if temporal_3d_recovered
                else "Verification passed."
            )

        decision_meta_dict = asdict(
            self.decision_brain.evaluate(
                session_id=session_id,
                raw_status=raw_status,
                liveness_score=liveness_score,
                similarity_score=similarity_score,
                quality_metrics=quality_dict,
                liveness_threshold=self.liveness_threshold,
                identity_threshold=self.identity_threshold,
            )
        )

        logger.info(
            "verify_frame raw=%s fair=%s elapsed_ms=%.1f",
            raw_status,
            decision_meta_dict["final_verdict"],
            (time.perf_counter() - t0) * 1000.0,
        )
        return PipelineResult(
            status=raw_status,
            verified=raw_verified,
            face_count=face_count,
            bbox=norm_bbox,
            is_live=is_live,
            liveness_score=liveness_score,
            blink_score=blink_score,
            identity_matched=identity_matched,
            similarity_score=similarity_score,
            head_pose_warning=head_pose_warning,
            eye_gaze_warning=eye_gaze_warning,
            pose_3d=pose_3d_dict,
            gaze_scores=gaze_scores_dict,
            quality_metrics=quality_dict,
            temporal_signals=temporal_dict,
            decision_meta=decision_meta_dict,
            reason=raw_reason,
        )

    def check_readiness(
        self,
        frames_bgr: list[np.ndarray],
        camera_meta: Optional[dict] = None,
    ) -> dict:
        """
        Pre-flight 3-second Camera Readiness Check:
        Verifies single centered face, readable lighting, sharpness, and live moving feed.
        """
        if not frames_bgr:
            return {"ready": False, "checks": {}, "issues": ["NO_FRAMES"], "quality_metrics": None}

        last_img = frames_bgr[-1]
        h, w = last_img.shape[:2]
        rgb = cv2.cvtColor(last_img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        with self._inference_lock:
            fd_res = self.face_detector.detect(mp_image)
        face_count = len(fd_res.detections)

        norm_bbox = None
        if face_count >= 1:
            bb = fd_res.detections[0].bounding_box
            norm_bbox = [
                round(max(0.0, bb.origin_x / max(1, w)), 4),
                round(max(0.0, bb.origin_y / max(1, h)), 4),
                round(min(1.0, bb.width / max(1, w)), 4),
                round(min(1.0, bb.height / max(1, h)), 4),
            ]

        quality = compute_quality_metrics(last_img, norm_bbox)
        live_feed_diff = (
            float(
                np.mean(
                    [
                        compute_frame_diff_score(frames_bgr[i - 1], frames_bgr[i])
                        for i in range(1, len(frames_bgr))
                    ]
                )
            )
            if len(frames_bgr) >= 2
            else 1.0
        )

        issues = list(quality.issues)
        if face_count == 0:
            issues.append("NO_FACE")
        elif face_count > 1:
            issues.append("MULTIPLE_FACES")
        if len(frames_bgr) >= 2 and live_feed_diff < 0.5:
            issues.append("FROZEN_CAMERA_FEED")

        cam = camera_meta or {}
        label = str(cam.get("label") or "").lower()
        from .session_memory import VIRTUAL_CAM_KEYWORDS

        virtual_cam = any(kw in label for kw in VIRTUAL_CAM_KEYWORDS)

        checks = {
            "single_face": face_count == 1,
            "framing_ok": "FACE_OFF_CENTER" not in issues and "FACE_TOO_SMALL" not in issues and face_count == 1,
            "lighting_ok": "LOW_LIGHTING" not in issues and "OVEREXPOSED" not in issues and "STRONG_BACKLIGHT" not in issues,
            "sharpness_ok": "BLURRY_CAMERA" not in issues,
            "live_feed_ok": "FROZEN_CAMERA_FEED" not in issues,
            "virtual_camera_detected": virtual_cam,
        }
        ready = (
            checks["single_face"]
            and checks["framing_ok"]
            and checks["lighting_ok"]
            and checks["sharpness_ok"]
            and checks["live_feed_ok"]
        )
        return {
            "ready": ready,
            "face_count": face_count,
            "bbox": norm_bbox,
            "live_feed_diff": round(live_feed_diff, 3),
            "checks": checks,
            "issues": issues,
            "quality_metrics": asdict(quality),
        }

    def verify_burst(
        self,
        frames_bgr: list[np.ndarray],
        reference_embedding: Optional[list[float]] = None,
        check_liveness: bool = True,
        check_identity: bool = True,
        check_gaze_pose: bool = True,
        session_id: Optional[str] = None,
        challenge_direction: Optional[str] = None,
        camera_meta: Optional[dict] = None,
    ) -> PipelineResult:
        """
        Server-verified 3–5 frame micro-burst verification:
        Computes 3D landmark parallax, optional active 3D head-turn challenge,
        and runs full liveness/identity/temporal verification on the sharpest frame.
        """
        if not frames_bgr:
            return PipelineResult(
                status="TECHNICAL_ERROR",
                verified=False,
                face_count=0,
                reason="No decodable frames in burst.",
            )

        poses: list[Optional[HeadPose3D]] = []
        landmarks_list: list[Optional[object]] = []
        blink_scores: list[float] = []
        sharpness_scores: list[float] = []

        for img in frames_bgr:
            fh, fw = img.shape[:2]
            sharpness_scores.append(compute_quality_metrics(img).laplacian_blur)
            if self.face_landmarker is not None:
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                with self._inference_lock:
                    lm_res = self.face_landmarker.detect(mp_img)
                if lm_res.face_landmarks:
                    lm0 = lm_res.face_landmarks[0]
                    landmarks_list.append(lm0)
                    poses.append(estimate_head_pose_3d(lm0, fw, fh))
                    bs0 = lm_res.face_blendshapes[0] if lm_res.face_blendshapes else None
                    blink_scores.append(_get_blink_score(bs0))
                    continue
            landmarks_list.append(None)
            poses.append(None)
            blink_scores.append(0.0)

        burst_res = evaluate_burst_motion(
            frames_bgr=frames_bgr,
            poses=poses,
            landmarks_list=landmarks_list,
            blink_scores=blink_scores,
            challenge_direction=challenge_direction,
        )

        # Pick sharpest frame in burst for CNN liveness + SFace identity + temporal update
        best_idx = int(np.argmax(sharpness_scores))
        base_res = self.verify_frame(
            image_bgr=frames_bgr[best_idx],
            reference_embedding=reference_embedding,
            check_liveness=check_liveness,
            check_identity=check_identity,
            check_gaze_pose=check_gaze_pose,
            strict_gaze_pose=False,
            liveness_mode="passive",
            session_id=session_id,
            camera_meta=camera_meta,
        )
        base_res.burst_motion = asdict(burst_res)

        # If server-side burst motion or active head-turn challenge failed, override to SPOOF_DETECTED
        if not burst_res.live_motion_verified and base_res.status == "VERIFIED":
            base_res.status = "SPOOF_DETECTED"
            base_res.verified = False
            base_res.is_live = False
            base_res.reason = burst_res.reason
        elif (
            base_res.status == "SPOOF_DETECTED"
            and burst_res.live_motion_verified
            and not burst_res.flags
            and not (
                base_res.temporal_signals
                and base_res.temporal_signals.get("replay_loop_detected")
            )
            and (
                not check_identity
                or reference_embedding is None
                or base_res.identity_matched is True
            )
            and (
                (
                    burst_res.parallax_delta >= 0.008
                    and (burst_res.yaw_span_deg >= 1.5 or burst_res.pitch_span_deg >= 1.5)
                )
                or (burst_res.challenge_passed is True)
                or (burst_res.blink_delta >= 0.12)
            )
        ):
            # Server-verified 3D geometry (parallax + yaw / blink / head-turn) + 1:1 identity
            # recovers passive single-frame CNN false positives (e.g., glasses glare, DroidCam).
            base_res.status = "VERIFIED"
            base_res.verified = True
            base_res.is_live = True
            base_res.reason = (
                "Verified via server-side 3D burst motion "
                "(recovered from passive CNN false positive)."
            )
            if base_res.decision_meta:
                base_res.decision_meta["final_verdict"] = "VERIFIED"
                base_res.decision_meta["is_punitive"] = False
                base_res.decision_meta["grant_watch_credit"] = True
                base_res.decision_meta["guidance_message"] = (
                    "Live 3D motion verified across burst — watch credit active."
                )
        return base_res

    def enroll_calibrated(
        self,
        frames_bgr: list[np.ndarray],
        pose_labels: Optional[list[str]] = None,
        session_id: Optional[str] = None,
    ) -> dict:
        """
        Multi-angle anti-spoof enrollment calibration (Front + Left + Right).
        Validates every angle for:
          1. Single clear face (sharpness, lighting, framing).
          2. Real 3D head rotation (yaw span >= 14 deg) + 3D nose-to-cheek parallax (>= 0.022)
             so a flat printed photo or static screen cannot be enrolled.
          3. Cross-angle 1:1 SFace embedding consistency (same person across all angles).
        Returns an L2-normalized multi-angle centroid 128-d embedding on success.
        """
        if len(frames_bgr) < 3:
            return {
                "ok": False,
                "embedding": None,
                "issues": ["INSUFFICIENT_ANGLES"],
                "angles": [],
                "reason": "At least 3 angle frames (front, left, right) are required for calibrated enrollment.",
            }

        from .burst_motion import _nose_cheek_ratio

        labels = pose_labels if (pose_labels and len(pose_labels) == len(frames_bgr)) else [
            f"angle_{i + 1}" for i in range(len(frames_bgr))
        ]
        issues: list[str] = []
        angles_meta: list[dict] = []
        embeddings: list[np.ndarray] = []
        yaws: list[float] = []
        ratios: list[float] = []

        for idx, img in enumerate(frames_bgr):
            label = labels[idx]
            h, w = img.shape[:2]
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            with self._inference_lock:
                fd_res = self.face_detector.detect(mp_img)
            face_count = len(fd_res.detections)
            if face_count == 0:
                issues.append(f"{label}:NO_FACE")
                angles_meta.append({"label": label, "ok": False, "issue": "NO_FACE"})
                continue
            if face_count > 1:
                issues.append(f"{label}:MULTIPLE_FACES")
                angles_meta.append({"label": label, "ok": False, "issue": "MULTIPLE_FACES"})
                continue

            bb = fd_res.detections[0].bounding_box
            norm_bbox = [
                round(max(0.0, bb.origin_x / max(1, w)), 4),
                round(max(0.0, bb.origin_y / max(1, h)), 4),
                round(min(1.0, bb.width / max(1, w)), 4),
                round(min(1.0, bb.height / max(1, h)), 4),
            ]
            q = compute_quality_metrics(img, norm_bbox)
            angle_issues: list[str] = []
            if q.laplacian_blur < 12.0:
                angle_issues.append("BLURRY_CAMERA")
            if q.face_luma_mean < 40.0:
                angle_issues.append("LOW_LIGHTING")
            if q.face_luma_mean > 235.0:
                angle_issues.append("OVEREXPOSED")
            if q.face_area_ratio < 0.04:
                angle_issues.append("FACE_TOO_SMALL")

            yaw_deg: Optional[float] = None
            pitch_deg: Optional[float] = None
            if self.face_landmarker is not None:
                with self._inference_lock:
                    lm_res = self.face_landmarker.detect(mp_img)
                if lm_res.face_landmarks:
                    lm0 = lm_res.face_landmarks[0]
                    p3d = estimate_head_pose_3d(lm0, w, h)
                    yaw_deg = p3d.yaw_deg
                    pitch_deg = p3d.pitch_deg
                    yaws.append(yaw_deg)
                    ratios.append(_nose_cheek_ratio(lm0))
                else:
                    angle_issues.append("LANDMARKS_UNAVAILABLE")

            emb, emb_err, yunet_cnt = self._extract_embedding_with_count(img)
            if emb_err or emb is None or yunet_cnt != 1:
                angle_issues.append(emb_err or "EMBEDDING_FAILED")
            else:
                embeddings.append(np.asarray(emb, dtype=np.float32))

            if angle_issues:
                for ai in angle_issues:
                    issues.append(f"{label}:{ai}")
            angles_meta.append(
                {
                    "label": label,
                    "ok": len(angle_issues) == 0,
                    "yaw_deg": round(yaw_deg, 1) if yaw_deg is not None else None,
                    "pitch_deg": round(pitch_deg, 1) if pitch_deg is not None else None,
                    "blur": q.laplacian_blur,
                    "luma": q.face_luma_mean,
                    "issues": angle_issues,
                }
            )

        yaw_span = round(float(max(yaws) - min(yaws)), 2) if len(yaws) >= 2 else 0.0
        parallax_delta = round(float(max(ratios) - min(ratios)), 4) if len(ratios) >= 2 else 0.0

        # Require genuine 3D head turn + parallax across the 3 angles (blocks flat photos)
        if len(yaws) >= 3:
            if yaw_span < 14.0:
                issues.append("INSUFFICIENT_HEAD_ROTATION")
            if parallax_delta < 0.022:
                issues.append("FLAT_2D_PHOTO_SUSPECT")

        # Require all angles to belong to the same person
        min_sim: Optional[float] = None
        if len(embeddings) >= 2:
            sims: list[float] = []
            for i in range(len(embeddings)):
                for j in range(i + 1, len(embeddings)):
                    va = embeddings[i]
                    vb = embeddings[j]
                    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
                    sim = float(np.dot(va, vb) / denom) if denom > 1e-8 else 0.0
                    sims.append(sim)
            min_sim = round(min(sims), 4)
            if min_sim < 0.30:
                issues.append("INCONSISTENT_IDENTITY_ACROSS_ANGLES")

        if issues or len(embeddings) < len(frames_bgr):
            friendly_map = {
                "INSUFFICIENT_HEAD_ROTATION": "Please turn your head clearly left and right during calibration.",
                "FLAT_2D_PHOTO_SUSPECT": "3D depth parallax not detected — flat photos or screens cannot be enrolled.",
                "INCONSISTENT_IDENTITY_ACROSS_ANGLES": "Captured angles do not match the same person.",
            }
            primary_reason = next(
                (friendly_map[k] for k in friendly_map if k in issues),
                f"Calibration failed ({', '.join(issues[:3])}). Ensure good lighting, clear focus, and only your face in frame.",
            )
            return {
                "ok": False,
                "embedding": None,
                "issues": issues,
                "angles": angles_meta,
                "yaw_span_deg": yaw_span,
                "parallax_delta": parallax_delta,
                "min_consistency_sim": min_sim,
                "reason": primary_reason,
            }

        # L2-normalized multi-angle centroid embedding
        mean_emb = np.mean(np.stack(embeddings, axis=0), axis=0)
        norm = float(np.linalg.norm(mean_emb))
        if norm > 1e-8:
            mean_emb = mean_emb / norm
        if session_id and hasattr(self, "session_memory") and self.session_memory is not None:
            self.session_memory.mark_3d_live(session_id)
        return {
            "ok": True,
            "embedding": [float(x) for x in mean_emb.tolist()],
            "issues": [],
            "angles": angles_meta,
            "yaw_span_deg": yaw_span,
            "parallax_delta": parallax_delta,
            "min_consistency_sim": min_sim,
            "reason": (
                f"3-angle calibration passed (Yaw Δ {yaw_span}°, "
                f"3D parallax {parallax_delta:.3f}, consistency {int((min_sim or 1.0) * 100)}%)."
            ),
        }

    def check_enrollment_step(
        self,
        image_bgr: np.ndarray,
        target_pose: str,
        front_yaw_deg: float = 0.0,
        first_side_sign: Optional[int] = None,
    ) -> dict:
        """
        Real-time pose & clarity gate for interactive 3-angle enrollment calibration.
        target_pose:
          - "front":    require centered head (|yaw| <= 10 deg, |pitch| <= 16 deg)
          - "side_1":   require head turned >= 11 deg from front_yaw_deg (either sign)
          - "side_2":   require head turned >= 11 deg in the OPPOSITE direction of first_side_sign
        """
        h, w = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        with self._inference_lock:
            fd_res = self.face_detector.detect(mp_img)
        face_count = len(fd_res.detections)
        if face_count == 0:
            return {
                "matched": False,
                "face_count": 0,
                "quality_ok": False,
                "yaw_deg": None,
                "pitch_deg": None,
                "side_sign": None,
                "issues": ["NO_FACE"],
                "instruction": "No face detected — position your face in the frame.",
            }
        if face_count > 1:
            return {
                "matched": False,
                "face_count": face_count,
                "quality_ok": False,
                "yaw_deg": None,
                "pitch_deg": None,
                "side_sign": None,
                "issues": ["MULTIPLE_FACES"],
                "instruction": "Multiple faces detected — only one person allowed.",
            }

        bb = fd_res.detections[0].bounding_box
        norm_bbox = [
            round(max(0.0, bb.origin_x / max(1, w)), 4),
            round(max(0.0, bb.origin_y / max(1, h)), 4),
            round(min(1.0, bb.width / max(1, w)), 4),
            round(min(1.0, bb.height / max(1, h)), 4),
        ]
        q = compute_quality_metrics(image_bgr, norm_bbox)
        issues: list[str] = []
        if q.laplacian_blur < 12.0:
            issues.append("BLURRY_CAMERA")
        if q.face_luma_mean < 40.0:
            issues.append("LOW_LIGHTING")
        if q.face_luma_mean > 235.0:
            issues.append("OVEREXPOSED")
        if q.face_area_ratio < 0.04:
            issues.append("FACE_TOO_SMALL")

        yaw_deg: Optional[float] = None
        pitch_deg: Optional[float] = None
        if self.face_landmarker is not None:
            with self._inference_lock:
                lm_res = self.face_landmarker.detect(mp_img)
            if lm_res.face_landmarks:
                p3d = estimate_head_pose_3d(lm_res.face_landmarks[0], w, h)
                yaw_deg = round(p3d.yaw_deg, 1)
                pitch_deg = round(p3d.pitch_deg, 1)
            else:
                issues.append("LANDMARKS_UNAVAILABLE")

        if issues or yaw_deg is None or pitch_deg is None:
            msg_map = {
                "BLURRY_CAMERA": "Camera is blurry — hold still or clean lens.",
                "LOW_LIGHTING": "Lighting too dim — face a light source.",
                "OVEREXPOSED": "Too bright / overexposed — reduce glare.",
                "FACE_TOO_SMALL": "Move closer to the camera.",
                "LANDMARKS_UNAVAILABLE": "Face landmarks not clear — look toward camera.",
            }
            hint = msg_map.get(issues[0], f"Adjust camera ({', '.join(issues)}).") if issues else "Keep face visible."
            return {
                "matched": False,
                "face_count": face_count,
                "quality_ok": len(issues) == 0,
                "yaw_deg": yaw_deg,
                "pitch_deg": pitch_deg,
                "side_sign": None,
                "issues": issues,
                "instruction": hint,
            }

        delta = yaw_deg - front_yaw_deg
        if target_pose == "front":
            if abs(yaw_deg) <= 12.0 and abs(pitch_deg) <= 16.0:
                return {
                    "matched": True,
                    "face_count": face_count,
                    "quality_ok": True,
                    "yaw_deg": yaw_deg,
                    "pitch_deg": pitch_deg,
                    "side_sign": 0,
                    "issues": [],
                    "instruction": f"Aligned! Click Capture Front Photo (Yaw {yaw_deg}°).",
                }
            return {
                "matched": False,
                "face_count": face_count,
                "quality_ok": True,
                "yaw_deg": yaw_deg,
                "pitch_deg": pitch_deg,
                "side_sign": None,
                "issues": ["POSE_NOT_CENTERED"],
                "instruction": f"Look STRAIGHT at camera (current Yaw {yaw_deg}°, need within ±12°).",
            }

        if target_pose == "side_1":
            if abs(delta) > 48.0:
                return {
                    "matched": False,
                    "face_count": face_count,
                    "quality_ok": True,
                    "yaw_deg": yaw_deg,
                    "pitch_deg": pitch_deg,
                    "side_sign": None,
                    "issues": ["TURNED_TOO_FAR"],
                    "instruction": f"Turned too far (Δ {delta:+.1f}°) — turn slightly back toward camera (13°–45°).",
                }
            if abs(delta) >= 13.0:
                sign = 1 if delta > 0 else -1
                return {
                    "matched": True,
                    "face_count": face_count,
                    "quality_ok": True,
                    "yaw_deg": yaw_deg,
                    "pitch_deg": pitch_deg,
                    "side_sign": sign,
                    "issues": [],
                    "instruction": f"Turn detected (Δ {delta:+.1f}°)! Click Capture Photo.",
                }
            return {
                "matched": False,
                "face_count": face_count,
                "quality_ok": True,
                "yaw_deg": yaw_deg,
                "pitch_deg": pitch_deg,
                "side_sign": None,
                "issues": ["TURN_FURTHER"],
                "instruction": f"Slightly turn head LEFT (current Δ {delta:+.1f}°, need 13°–45°).",
            }

        # target_pose == "side_2": must turn to the OPPOSITE side of first_side_sign
        expected_sign = -int(first_side_sign) if first_side_sign in (-1, 1) else 1
        progress = delta * expected_sign
        if progress > 48.0:
            return {
                "matched": False,
                "face_count": face_count,
                "quality_ok": True,
                "yaw_deg": yaw_deg,
                "pitch_deg": pitch_deg,
                "side_sign": None,
                "issues": ["TURNED_TOO_FAR"],
                "instruction": f"Turned too far (Δ {progress:+.1f}°) — turn slightly back toward camera (13°–45°).",
            }
        if progress >= 13.0:
            return {
                "matched": True,
                "face_count": face_count,
                "quality_ok": True,
                "yaw_deg": yaw_deg,
                "pitch_deg": pitch_deg,
                "side_sign": expected_sign,
                "issues": [],
                "instruction": f"Opposite turn detected (Δ {progress:+.1f}°)! Click Capture Photo.",
            }
        return {
            "matched": False,
            "face_count": face_count,
            "quality_ok": True,
            "yaw_deg": yaw_deg,
            "pitch_deg": pitch_deg,
            "side_sign": None,
            "issues": ["TURN_OPPOSITE"],
            "instruction": f"Now slightly turn head to the OPPOSITE side (progress {progress:+.1f}°, need 13°–45°).",
        }
