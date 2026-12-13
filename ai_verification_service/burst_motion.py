"""
Server-verified 3–5 frame micro-burst motion, 3D landmark parallax, and active
3D head-turn challenge verification.

Replaces untrusted client-supplied `motion_detected` flags with server-side
geometric and pixel-residual analysis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .camera_quality import compute_frame_diff_score
from .pose_gaze import HeadPose3D


@dataclass
class BurstMotionResult:
    frame_count: int
    mean_pixel_diff: float
    yaw_span_deg: float
    pitch_span_deg: float
    parallax_delta: float
    blink_delta: float
    live_motion_verified: bool
    challenge_direction: Optional[str] = None
    challenge_passed: Optional[bool] = None
    flags: list[str] = field(default_factory=list)
    reason: str = ""


def _nose_cheek_ratio(landmarks) -> float:
    nose = landmarks[1]
    left_cheek = landmarks[234]
    right_cheek = landmarks[454]
    face_w = max(1e-5, abs(right_cheek.x - left_cheek.x))
    return float((nose.x - left_cheek.x) / face_w)


def evaluate_burst_motion(
    frames_bgr: list[np.ndarray],
    poses: list[Optional[HeadPose3D]],
    landmarks_list: list[Optional[object]],
    blink_scores: list[float],
    challenge_direction: Optional[str] = None,
) -> BurstMotionResult:
    """
    Evaluate real 3D human micro-motion vs static/planar-2D spoofs across a
    short 3–5 frame burst captured over ~1.5 seconds.
    """
    n = len(frames_bgr)
    if n < 2:
        return BurstMotionResult(
            frame_count=n,
            mean_pixel_diff=0.0,
            yaw_span_deg=0.0,
            pitch_span_deg=0.0,
            parallax_delta=0.0,
            blink_delta=0.0,
            live_motion_verified=False,
            challenge_direction=challenge_direction,
            challenge_passed=False if challenge_direction else None,
            flags=["INSUFFICIENT_FRAMES"],
            reason="At least 2 frames are required for burst motion verification.",
        )

    diffs = [
        compute_frame_diff_score(frames_bgr[i - 1], frames_bgr[i])
        for i in range(1, n)
    ]
    mean_diff = float(np.mean(diffs))

    valid_poses = [p for p in poses if p is not None]
    if valid_poses:
        yaws = [p.yaw_deg for p in valid_poses]
        pitches = [p.pitch_deg for p in valid_poses]
        yaw_span = float(max(yaws) - min(yaws))
        pitch_span = float(max(pitches) - min(pitches))
    else:
        yaws = []
        yaw_span = 0.0
        pitch_span = 0.0

    ratios = [_nose_cheek_ratio(lm) for lm in landmarks_list if lm is not None]
    parallax_delta = float(max(ratios) - min(ratios)) if len(ratios) >= 2 else 0.0
    blink_delta = float(max(blink_scores) - min(blink_scores)) if len(blink_scores) >= 2 else 0.0

    flags: list[str] = []
    if mean_diff < 0.8 and yaw_span < 0.4 and blink_delta < 0.05:
        flags.append("STATIC_FEED")
    elif mean_diff > 4.0 and parallax_delta < 0.008 and yaw_span < 1.0 and blink_delta < 0.08:
        flags.append("PLANAR_2D_MOTION_SUSPECT")

    # Active 1-second 3D head-turn challenge verification (when requested)
    challenge_passed: Optional[bool] = None
    if challenge_direction in ("left", "right"):
        if len(yaws) < 2:
            challenge_passed = False
            flags.append("CHALLENGE_POSE_UNAVAILABLE")
        else:
            start_yaw = yaws[0]
            if challenge_direction == "left":
                # Accepting either signed direction if mirrored webcam, check >= 10 deg span
                delta_left = start_yaw - min(yaws)
                delta_right = max(yaws) - start_yaw
                challenge_passed = (delta_left >= 10.0) or (yaw_span >= 12.0 and delta_left >= 6.0)
                if not challenge_passed and delta_right >= 10.0:
                    flags.append("CHALLENGE_WRONG_DIRECTION")
            else:
                delta_right = max(yaws) - start_yaw
                delta_left = start_yaw - min(yaws)
                challenge_passed = (delta_right >= 10.0) or (yaw_span >= 12.0 and delta_right >= 6.0)
                if not challenge_passed and delta_left >= 10.0:
                    flags.append("CHALLENGE_WRONG_DIRECTION")
            if not challenge_passed:
                flags.append("HEAD_TURN_CHALLENGE_FAILED")

    # Live motion passes if feed is non-static, non-planar, and passes active challenge (if any)
    passive_motion_ok = (
        "STATIC_FEED" not in flags
        and "PLANAR_2D_MOTION_SUSPECT" not in flags
        and (mean_diff >= 0.8 or yaw_span >= 0.8 or blink_delta >= 0.12)
    )
    live_ok = passive_motion_ok and (challenge_passed is not False)

    if live_ok:
        reason = "Server-side multi-frame motion and 3D geometry verified."
    elif "STATIC_FEED" in flags:
        reason = "Static or frozen camera feed detected across burst frames."
    elif "PLANAR_2D_MOTION_SUSPECT" in flags:
        reason = "2D planar motion without 3D facial parallax detected."
    elif challenge_passed is False:
        reason = f"3D head-turn challenge ({challenge_direction}) not satisfied (yaw span={yaw_span:.1f} deg)."
    else:
        reason = "Insufficient live facial motion detected."

    return BurstMotionResult(
        frame_count=n,
        mean_pixel_diff=round(mean_diff, 3),
        yaw_span_deg=round(yaw_span, 2),
        pitch_span_deg=round(pitch_span, 2),
        parallax_delta=round(parallax_delta, 4),
        blink_delta=round(blink_delta, 3),
        live_motion_verified=live_ok,
        challenge_direction=challenge_direction,
        challenge_passed=challenge_passed,
        flags=flags,
        reason=reason,
    )
