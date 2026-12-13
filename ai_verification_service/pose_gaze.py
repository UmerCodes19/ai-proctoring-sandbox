"""
True 3D Head-Pose estimation (OpenCV solvePnP) and Both-Eyes orientation module.

Replaces the buggy `angles * 360` scaling in legacy `head_pose_estimation.py`
and the left-eye-only limitation in legacy `eye_tracker.py`.
Reports objective physical orientation angles (yaw/pitch/roll degrees) and
advisory gaze flags without claiming cognitive attention.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

# Canonical 3D generic head model points (mm) matching 6 stable MediaPipe 478 landmarks:
# 1: Nose tip, 152: Chin, 33: Left eye outer, 263: Right eye outer,
# 61: Left mouth corner, 291: Right mouth corner
_MODEL_POINTS_3D = np.array(
    [
        (0.0, 0.0, 0.0),          # Nose tip (1)
        (0.0, -63.6, -12.5),      # Chin (152)
        (-43.3, 32.7, -26.0),     # Left eye outer corner (33)
        (43.3, 32.7, -26.0),      # Right eye outer corner (263)
        (-28.9, -28.9, -24.1),    # Left mouth corner (61)
        (28.9, -28.9, -24.1),     # Right mouth corner (291)
    ],
    dtype=np.float64,
)
_LANDMARK_IDS = (1, 152, 33, 263, 61, 291)


@dataclass
class HeadPose3D:
    yaw_deg: float     # Negative = turned left, Positive = turned right
    pitch_deg: float   # Negative = looking down, Positive = looking up
    roll_deg: float    # Head tilt
    warning: Optional[str] = None


def estimate_head_pose_3d(
    landmarks,
    image_w: int,
    image_h: int,
    yaw_limit_deg: float = 28.0,
    pitch_limit_deg: float = 24.0,
) -> HeadPose3D:
    """Compute 3D head Euler angles (yaw, pitch, roll in degrees) via cv2.solvePnP."""
    image_points = np.array(
        [
            (landmarks[idx].x * image_w, landmarks[idx].y * image_h)
            for idx in _LANDMARK_IDS
        ],
        dtype=np.float64,
    )

    focal_length = float(max(image_w, image_h))
    center = (image_w / 2.0, image_h / 2.0)
    camera_matrix = np.array(
        [
            [focal_length, 0.0, center[0]],
            [0.0, focal_length, center[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    ok, rvec, tvec = cv2.solvePnP(
        _MODEL_POINTS_3D,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return HeadPose3D(yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0, warning=None)

    rmat, _ = cv2.Rodrigues(rvec)
    # Decompose rotation matrix into Euler angles in degrees
    sy = float(np.sqrt(rmat[0, 0] ** 2 + rmat[1, 0] ** 2))
    if sy > 1e-6:
        pitch = float(np.degrees(np.arctan2(-rmat[2, 1], rmat[2, 2])))
        yaw = float(np.degrees(np.arctan2(rmat[2, 0], sy)))
        roll = float(np.degrees(np.arctan2(-rmat[1, 0], rmat[0, 0])))
    else:
        pitch = float(np.degrees(np.arctan2(rmat[1, 2], rmat[1, 1])))
        yaw = float(np.degrees(np.arctan2(rmat[2, 0], sy)))
        roll = 0.0

    # Normalize pitch into [-90, 90] around frontal face orientation
    if pitch > 90.0:
        pitch -= 180.0
    elif pitch < -90.0:
        pitch += 180.0

    warning: Optional[str] = None
    if abs(yaw) > yaw_limit_deg:
        direction = "Right" if yaw > 0 else "Left"
        warning = f"Head Turned Away ({direction}, {yaw:+.1f} deg)"
    elif abs(pitch) > pitch_limit_deg:
        direction = "Up" if pitch > 0 else "Down"
        warning = f"Head Tilted ({direction}, {pitch:+.1f} deg)"

    return HeadPose3D(
        yaw_deg=round(yaw, 2),
        pitch_deg=round(pitch, 2),
        roll_deg=round(roll, 2),
        warning=warning,
    )


def evaluate_both_eyes_gaze(blendshapes) -> tuple[Optional[str], dict[str, float]]:
    """
    Evaluate both-eyes horizontal and vertical gaze blendshapes cleanly.
    Returns (advisory_warning_or_None, gaze_scores_dict).
    """
    if not blendshapes:
        return None, {}

    bs = {c.category_name: float(c.score) for c in blendshapes}
    look_left = 0.5 * (bs.get("eyeLookOutLeft", 0.0) + bs.get("eyeLookInRight", 0.0))
    look_right = 0.5 * (bs.get("eyeLookInLeft", 0.0) + bs.get("eyeLookOutRight", 0.0))
    look_up = 0.5 * (bs.get("eyeLookUpLeft", 0.0) + bs.get("eyeLookUpRight", 0.0))
    look_down = 0.5 * (bs.get("eyeLookDownLeft", 0.0) + bs.get("eyeLookDownRight", 0.0))

    scores = {
        "left": round(look_left, 3),
        "right": round(look_right, 3),
        "up": round(look_up, 3),
        "down": round(look_down, 3),
    }

    warning: Optional[str] = None
    if look_left > 0.55:
        warning = "Eyes Oriented Left"
    elif look_right > 0.55:
        warning = "Eyes Oriented Right"
    elif look_up > 0.50:
        warning = "Eyes Oriented Up"
    elif look_down > 0.65:
        warning = "Eyes Oriented Down"

    return warning, scores
