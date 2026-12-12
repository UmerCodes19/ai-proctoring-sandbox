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
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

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
        self.identity_threshold = identity_threshold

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

    def extract_embedding(self, image_bgr: np.ndarray) -> tuple[Optional[list[float]], str]:
        """
        Detect a single face and extract its 128-d L2-normalized SFace embedding.
        Returns (embedding_list, error_code_if_any).
        """
        h, w = image_bgr.shape[:2]
        self.yunet.setInputSize((w, h))
        _, faces = self.yunet.detect(image_bgr)
        if faces is None or len(faces) == 0:
            return None, "NO_FACE"
        if len(faces) > 1:
            return None, "MULTIPLE_FACES"

        aligned = self.sface.alignCrop(image_bgr, faces[0])
        feat = self.sface.feature(aligned)
        embedding = feat.flatten().astype(float).tolist()
        return embedding, ""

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
        liveness_mode: str = "hybrid",
        motion_detected: bool = False,
    ) -> PipelineResult:
        """
        Run the full multi-stage verification pipeline on a single BGR frame.
        Runs all enabled stages so full telemetry (bbox, pose, liveness, identity)
        is always returned to the caller.
        """
        h, w = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Stage 1: Face Detection (VijayDayakaran blaze_face_short_range.tflite)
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

        # Stage 2: Head Pose, Eye-Gaze & Blink (VijayDayakaran FaceLandmarker)
        head_pose_warning = None
        eye_gaze_warning = None
        blink_score = 0.0
        if check_gaze_pose and self.face_landmarker is not None:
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
                head_pose_warning = _check_head_pose_clean(lm_res.face_landmarks[0])
                if lm_res.face_blendshapes:
                    eye_gaze_warning = track_eye(lm_res.face_blendshapes[0])
                    blink_score = _get_blink_score(lm_res.face_blendshapes[0])

        # Stage 3: Liveness / Anti-Spoofing (Faceplugin + optional Hybrid motion/blink)
        is_live: Optional[bool] = None
        liveness_score: Optional[float] = None
        if check_liveness:
            live_res = self.liveness_detector.predict(image_bgr)
            liveness_score = float(live_res.score)
            passive_live = bool(live_res.is_live)
            if liveness_mode == "hybrid":
                # Virtual webcams (e.g. DroidCam watermarks) can skew single-frame CNNs;
                # natural eye blink or verified inter-frame facial motion confirms live presence.
                is_live = passive_live or (blink_score >= 0.35) or bool(motion_detected)
            else:
                is_live = passive_live

        # Stage 4: 1:1 Face Identity Matching (OpenCV Zoo YuNet + SFace)
        identity_matched: Optional[bool] = None
        similarity_score: Optional[float] = None
        if check_identity and reference_embedding is not None:
            probe_emb, emb_err = self.extract_embedding(image_bgr)
            if emb_err == "" and probe_emb is not None:
                identity_matched, similarity_score = self.match_embeddings(
                    reference_embedding, probe_emb
                )
            elif emb_err == "MULTIPLE_FACES":
                return PipelineResult(
                    status="MULTIPLE_FACES",
                    verified=False,
                    face_count=2,
                    bbox=norm_bbox,
                    is_live=is_live,
                    liveness_score=liveness_score,
                    blink_score=blink_score,
                    reason="Multiple faces detected during identity matching.",
                )

        # Final Verdict (all telemetry populated above)
        if check_liveness and is_live is False:
            return PipelineResult(
                status="SPOOF_DETECTED",
                verified=False,
                face_count=face_count,
                bbox=norm_bbox,
                is_live=False,
                liveness_score=liveness_score,
                blink_score=blink_score,
                identity_matched=identity_matched,
                similarity_score=similarity_score,
                head_pose_warning=head_pose_warning,
                eye_gaze_warning=eye_gaze_warning,
                reason=f"Presentation attack / spoof detected (CNN score={liveness_score:.4f}).",
            )

        if check_identity and reference_embedding is not None and identity_matched is False:
            return PipelineResult(
                status="IDENTITY_MISMATCH",
                verified=False,
                face_count=face_count,
                bbox=norm_bbox,
                is_live=is_live,
                liveness_score=liveness_score,
                blink_score=blink_score,
                identity_matched=False,
                similarity_score=similarity_score,
                head_pose_warning=head_pose_warning,
                eye_gaze_warning=eye_gaze_warning,
                reason=f"Face identity mismatch (similarity={similarity_score:.4f}).",
            )

        if strict_gaze_pose and (head_pose_warning or eye_gaze_warning):
            return PipelineResult(
                status="LOOKING_AWAY",
                verified=False,
                face_count=face_count,
                bbox=norm_bbox,
                is_live=is_live,
                liveness_score=liveness_score,
                blink_score=blink_score,
                identity_matched=identity_matched,
                similarity_score=similarity_score,
                head_pose_warning=head_pose_warning,
                eye_gaze_warning=eye_gaze_warning,
                reason=head_pose_warning or eye_gaze_warning or "Looking away",
            )

        return PipelineResult(
            status="VERIFIED",
            verified=True,
            face_count=face_count,
            bbox=norm_bbox,
            is_live=is_live,
            liveness_score=liveness_score,
            blink_score=blink_score,
            identity_matched=identity_matched,
            similarity_score=similarity_score,
            head_pose_warning=head_pose_warning,
            eye_gaze_warning=eye_gaze_warning,
            reason="Verification passed.",
        )
