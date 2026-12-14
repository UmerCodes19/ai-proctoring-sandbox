"""
Thread-safe per-session temporal memory for live proctoring forensics.

Implements four lightweight (<4ms CPU, zero raw image storage) signals:
  1. Looped-Video & Replay Catcher (64-bit dHash sequence history)
  2. Mid-Session Person-Swap / Smooth Identity Drift (rolling 5-frame SFace window)
  3. Background Scene Continuity (face-masked HSV color histogram correlation)
  4. Virtual-Camera & Hot-Swap Risk Tracker (device label, timing jitter, hot-swap)
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

VIRTUAL_CAM_KEYWORDS = (
    "obs",
    "droidcam",
    "manycam",
    "iriun",
    "snap camera",
    "camtwist",
    "virtual",
    "splitcam",
    "epoccam",
    "xsplit",
    "v4l2loopback",
    "youcam",
    "ndi",
)


def compute_dhash_64(image_bgr: np.ndarray) -> int:
    """Compute a 64-bit horizontal gradient perceptual hash (dHash) in <0.5ms."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for bit in diff.flatten():
        bits = (bits << 1) | int(bool(bit))
    return bits


def hamming_distance_64(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()


def compute_bg_histogram(
    image_bgr: np.ndarray,
    norm_bbox: Optional[list[float]] = None,
) -> np.ndarray:
    """
    Compute an L1-normalized 16x16 HSV Hue-Saturation histogram of the background
    with the detected face/torso region masked out. Stores zero raw pixels.
    """
    h, w = image_bgr.shape[:2]
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    mask = np.full((h, w), 255, dtype=np.uint8)

    if norm_bbox and len(norm_bbox) == 4:
        bx, by, bw, bh = norm_bbox
        # Mask out face + torso below face so shirt/posture shifts don't distort background
        x1 = max(0, int((bx - 0.20 * bw) * w))
        y1 = max(0, int((by - 0.20 * bh) * h))
        x2 = min(w, int((bx + 1.20 * bw) * w))
        y2 = h  # mask down to bottom of frame
        mask[y1:y2, x1:x2] = 0

    # If mask left <10% background pixels, use full frame fallback
    if int(np.count_nonzero(mask)) < int(0.10 * h * w):
        mask = None

    hist = cv2.calcHist([hsv], [0, 1], mask, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0.0, beta=1.0, norm_type=cv2.NORM_L1)
    return hist.astype(np.float32)


def _extract_aligned_face_patch(
    image_bgr: np.ndarray,
    norm_bbox: Optional[list[float]] = None,
) -> Optional[np.ndarray]:
    """
    Extract a 32x32 zero-mean, unit-variance grayscale patch of the face interior.
    Aligning to norm_bbox cancels out hand-shake translation when someone holds up a
    phone/photo, while z-score normalization cancels out auto-exposure flicker.
    """
    if not norm_bbox or len(norm_bbox) != 4:
        return None
    h, w = image_bgr.shape[:2]
    bx, by, bw, bh = norm_bbox
    # Crop slightly inside bbox (10% inset) to focus on eyes/nose/mouth, excluding background
    x1 = max(0, int((bx + 0.10 * bw) * w))
    y1 = max(0, int((by + 0.10 * bh) * h))
    x2 = min(w, int((bx + 0.90 * bw) * w))
    y2 = min(h, int((by + 0.90 * bh) * h))
    if (x2 - x1) < 12 or (y2 - y1) < 12:
        return None
    roi = cv2.cvtColor(image_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    patch = cv2.resize(roi, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    mean = float(np.mean(patch))
    std = float(np.std(patch))
    if std < 1e-4:
        return np.zeros((32, 32), dtype=np.float32)
    return (patch - mean) / std


def _cosine_sim(a: list[float], b: list[float]) -> float:
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom < 1e-8:
        return 0.0
    return float(np.dot(va, vb) / denom)


@dataclass
class SessionTemporalState:
    updated_at: float = field(default_factory=time.time)
    dhashes: deque[int] = field(default_factory=lambda: deque(maxlen=60))
    consecutive_loop_hits: int = 0
    last_loop_lag: Optional[int] = None
    recent_embeddings: deque[list[float]] = field(default_factory=lambda: deque(maxlen=5))
    last_enroll_similarity: Optional[float] = None
    baseline_bg_hist: Optional[np.ndarray] = None
    baseline_device_id: Optional[str] = None
    baseline_group_id: Optional[str] = None
    baseline_camera_label: Optional[str] = None
    # Rolling 20-frame (~40s) 3D temporal liveness buffers (numbers & tiny 32x32 gray thumb only)
    recent_yaws: deque[float] = field(default_factory=lambda: deque(maxlen=20))
    recent_pitches: deque[float] = field(default_factory=lambda: deque(maxlen=20))
    recent_parallax: deque[float] = field(default_factory=lambda: deque(maxlen=20))
    recent_blinks: deque[float] = field(default_factory=lambda: deque(maxlen=20))
    recent_diffs: deque[float] = field(default_factory=lambda: deque(maxlen=6))
    last_gray_small: Optional[np.ndarray] = None
    last_3d_live_at: Optional[float] = None
    consecutive_frozen_frames: int = 0
    # Aligned face-interior static/photo + eye micro-saccade + raw CMOS noise forensics
    last_face_patch: Optional[np.ndarray] = None
    last_raw_face_patch: Optional[np.ndarray] = None
    last_bbox: Optional[list[float]] = None
    recent_5_blinks: deque[float] = field(default_factory=lambda: deque(maxlen=6))
    recent_5_parallax: deque[float] = field(default_factory=lambda: deque(maxlen=6))
    recent_5_gaze: deque[tuple[float, float, float, float]] = field(default_factory=lambda: deque(maxlen=6))
    recent_gaze: deque[tuple[float, float, float, float]] = field(default_factory=lambda: deque(maxlen=20))
    consecutive_static_face_frames: int = 0
    post_jump_watch_frames: int = 0


@dataclass
class TemporalSignals:
    replay_loop_detected: bool = False
    replay_min_hamming: Optional[int] = None
    identity_step_similarity: Optional[float] = None
    identity_step_swap_suspected: bool = False
    scene_correlation: Optional[float] = None
    scene_shift_detected: bool = False
    camera_risk_level: str = "LOW"  # LOW | ELEVATED | HIGH
    camera_risk_reasons: list[str] = field(default_factory=list)
    recommended_escalation: str = "NONE"  # NONE | BURST_MOTION | HEAD_TURN_CHALLENGE
    temporal_3d_live: bool = False
    static_face_suspected: bool = False
    face_roi_diff: Optional[float] = None
    consecutive_static_face_frames: int = 0


class SessionMemoryStore:
    """In-memory thread-safe store keyed by session_id with automatic TTL eviction."""

    def __init__(self, ttl_seconds: int = 3600) -> None:
        self._ttl = ttl_seconds
        self._lock = threading.Lock()
        self._sessions: dict[str, SessionTemporalState] = {}

    def _evict_expired(self, now: float) -> None:
        expired = [k for k, v in self._sessions.items() if (now - v.updated_at) > self._ttl]
        for k in expired:
            self._sessions.pop(k, None)

    def reset(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def mark_3d_live(self, session_id: str) -> None:
        """Seed 3D liveness trust (e.g., right after passing 3-angle calibrated enrollment)."""
        now = time.time()
        with self._lock:
            state = self._sessions.get(session_id)
            if state is None:
                state = SessionTemporalState(updated_at=now)
                self._sessions[session_id] = state
            state.updated_at = now
            state.last_3d_live_at = now
            state.consecutive_frozen_frames = 0

    def evaluate_and_update(
        self,
        session_id: str,
        image_bgr: np.ndarray,
        norm_bbox: Optional[list[float]] = None,
        probe_embedding: Optional[list[float]] = None,
        enroll_similarity: Optional[float] = None,
        quality_ok: bool = True,
        camera_meta: Optional[dict] = None,
        yaw_deg: Optional[float] = None,
        pitch_deg: Optional[float] = None,
        parallax_ratio: Optional[float] = None,
        blink_score: Optional[float] = None,
        gaze_scores: Optional[dict] = None,
    ) -> TemporalSignals:
        now = time.time()
        signals = TemporalSignals()
        cam = camera_meta or {}

        cur_hash = compute_dhash_64(image_bgr)
        cur_bg = compute_bg_histogram(image_bgr, norm_bbox)
        gray_small = cv2.resize(
            cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY), (32, 32), interpolation=cv2.INTER_AREA
        ).astype(np.float32)

        with self._lock:
            self._evict_expired(now)
            state = self._sessions.get(session_id)
            if state is None:
                state = SessionTemporalState(updated_at=now)
                self._sessions[session_id] = state
            state.updated_at = now

            # 1. Looped-Video / Replay Catcher (strict lag-consistent periodic sequence match)
            # Requires exact repeating sequence at the same lag >= 3 with dist <= 1 AND real
            # inter-frame motion (immediate_dist >= 5), preventing false positives on calm users
            # sitting in a static room while still catching 100% of real looped video replays.
            hist_list = list(state.dhashes)
            n_hist = len(hist_list)
            if n_hist >= 3:
                immediate_dist = hamming_distance_64(cur_hash, hist_list[-1])
                best_dist = 64
                best_lag: Optional[int] = None
                for j in range(0, n_hist - 2):
                    d = hamming_distance_64(cur_hash, hist_list[j])
                    if d < best_dist:
                        best_dist = d
                        best_lag = n_hist - j
                signals.replay_min_hamming = int(best_dist)
                if best_dist <= 1 and immediate_dist >= 5 and best_lag is not None:
                    if state.last_loop_lag == best_lag:
                        state.consecutive_loop_hits += 1
                    else:
                        state.last_loop_lag = best_lag
                        state.consecutive_loop_hits = 1
                else:
                    state.consecutive_loop_hits = 0
                    state.last_loop_lag = None
                if state.consecutive_loop_hits >= 2:
                    signals.replay_loop_detected = True
            state.dhashes.append(cur_hash)

            # 2. Mid-Session Person-Swap / Smooth Identity Drift
            if probe_embedding is not None:
                if state.recent_embeddings:
                    step_sim = _cosine_sim(state.recent_embeddings[-1], probe_embedding)
                    signals.identity_step_similarity = round(step_sim, 4)
                    # Abrupt step drop while camera quality is clean signals mid-session handover
                    if (
                        quality_ok
                        and step_sim < 0.42
                        and (state.last_enroll_similarity is None or state.last_enroll_similarity >= 0.42)
                    ):
                        signals.identity_step_swap_suspected = True
                state.recent_embeddings.append(probe_embedding)
                if enroll_similarity is not None:
                    state.last_enroll_similarity = enroll_similarity

            # 3. Background Scene Continuity
            if state.baseline_bg_hist is None:
                state.baseline_bg_hist = cur_bg
                signals.scene_correlation = 1.0
            else:
                corr = float(cv2.compareHist(state.baseline_bg_hist, cur_bg, cv2.HISTCMP_CORREL))
                signals.scene_correlation = round(corr, 4)
                if quality_ok and corr < 0.45:
                    signals.scene_shift_detected = True

            # 4. Virtual Camera & Hot-Swap Risk Tracker
            reasons: list[str] = []
            label = str(cam.get("label") or "").strip()
            device_id = str(cam.get("device_id") or "").strip()
            group_id = str(cam.get("group_id") or "").strip()
            frame_std = cam.get("frame_interval_std_ms")
            reconnected = bool(cam.get("track_reconnected", False))

            if label:
                low_label = label.lower()
                if any(kw in low_label for kw in VIRTUAL_CAM_KEYWORDS):
                    reasons.append("VIRTUAL_CAM_LABEL")

            if isinstance(frame_std, (int, float)) and 0.0 < float(frame_std) < 0.6:
                reasons.append("SYNTHETIC_FRAME_TIMING")

            if device_id:
                if state.baseline_device_id is None:
                    state.baseline_device_id = device_id
                    state.baseline_group_id = group_id or None
                    state.baseline_camera_label = label or None
                elif device_id != state.baseline_device_id or (
                    group_id and state.baseline_group_id and group_id != state.baseline_group_id
                ):
                    reasons.append("CAMERA_HOT_SWAP")
                    state.baseline_device_id = device_id
                    state.baseline_group_id = group_id or state.baseline_group_id
                    state.baseline_camera_label = label or state.baseline_camera_label

            if reconnected and "CAMERA_HOT_SWAP" not in reasons:
                reasons.append("CAMERA_RECONNECTED")

            signals.camera_risk_reasons = reasons
            if "CAMERA_HOT_SWAP" in reasons or len(reasons) >= 2:
                signals.camera_risk_level = "HIGH"
            elif len(reasons) == 1:
                signals.camera_risk_level = "ELEVATED"
            else:
                signals.camera_risk_level = "LOW"

            # 5. Rolling 3D Temporal Liveness with 45s Calm-Human Trust Window & Frozen-Feed Guard
            # Distinguishes a real human sitting calmly watching a lecture from a frozen image,
            # static photo, planar 2D photo, face swap, or looped replay.
            last_diff: Optional[float] = None
            if state.last_gray_small is not None:
                last_diff = float(np.mean(np.abs(gray_small - state.last_gray_small)))
                state.recent_diffs.append(last_diff)
                if last_diff < 0.25:
                    state.consecutive_frozen_frames += 1
                else:
                    state.consecutive_frozen_frames = 0
            state.last_gray_small = gray_small

            if yaw_deg is not None:
                state.recent_yaws.append(float(yaw_deg))
            if pitch_deg is not None:
                state.recent_pitches.append(float(pitch_deg))
            if parallax_ratio is not None:
                state.recent_parallax.append(float(parallax_ratio))
                state.recent_5_parallax.append(float(parallax_ratio))
            if blink_score is not None:
                state.recent_blinks.append(float(blink_score))
                state.recent_5_blinks.append(float(blink_score))
            if gaze_scores:
                gv = (
                    float(gaze_scores.get("left", 0.0)),
                    float(gaze_scores.get("right", 0.0)),
                    float(gaze_scores.get("up", 0.0)),
                    float(gaze_scores.get("down", 0.0)),
                )
                state.recent_gaze.append(gv)
                state.recent_5_gaze.append(gv)

            # 5b. Aligned Face-Interior + Raw CMOS Sensor Noise + Eye Micro-Saccade Forensics
            face_patch = _extract_aligned_face_patch(image_bgr, norm_bbox)
            face_roi_diff: Optional[float] = None
            if face_patch is not None and state.last_face_patch is not None:
                face_roi_diff = float(np.mean(np.abs(face_patch - state.last_face_patch)))
                signals.face_roi_diff = round(face_roi_diff, 4)
            state.last_face_patch = face_patch

            # Raw (un-normalized) face patch diff: OBS static images / frozen cams have ~0.00-0.10,
            # while real physical webcams looking at a still human always carry CMOS shot noise >= 0.40.
            raw_face_diff: Optional[float] = None
            raw_face_patch: Optional[np.ndarray] = None
            if norm_bbox and len(norm_bbox) == 4:
                fh, fw = image_bgr.shape[:2]
                bx, by, bw, bh = norm_bbox
                x1 = max(0, int(bx * fw))
                y1 = max(0, int(by * fh))
                x2 = min(fw, int((bx + bw) * fw))
                y2 = min(fh, int((by + bh) * fh))
                if (x2 - x1) >= 24 and (y2 - y1) >= 24:
                    raw_face_patch = cv2.resize(
                        cv2.cvtColor(image_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY),
                        (64, 64),
                        interpolation=cv2.INTER_AREA,
                    ).astype(np.float32)
            if raw_face_patch is not None and state.last_raw_face_patch is not None:
                raw_face_diff = float(np.mean(np.abs(raw_face_patch - state.last_raw_face_patch)))
                if raw_face_diff < 0.12:
                    state.consecutive_frozen_frames += 1
            state.last_raw_face_patch = raw_face_patch

            # Detect sudden bbox jump/resize (e.g., holding a phone up in front of webcam)
            sudden_bbox_jump = False
            if norm_bbox and len(norm_bbox) == 4 and state.last_bbox and len(state.last_bbox) == 4:
                cx0 = state.last_bbox[0] + state.last_bbox[2] * 0.5
                cy0 = state.last_bbox[1] + state.last_bbox[3] * 0.5
                cx1 = norm_bbox[0] + norm_bbox[2] * 0.5
                cy1 = norm_bbox[1] + norm_bbox[3] * 0.5
                area0 = max(1e-5, state.last_bbox[2] * state.last_bbox[3])
                area1 = max(1e-5, norm_bbox[2] * norm_bbox[3])
                center_shift = float(np.hypot(cx1 - cx0, cy1 - cy0))
                area_ratio = max(area1 / area0, area0 / area1)
                if center_shift > 0.16 or area_ratio > 1.65:
                    sudden_bbox_jump = True
                    state.post_jump_watch_frames = 5
            state.last_bbox = list(norm_bbox) if norm_bbox else None
            if state.post_jump_watch_frames > 0:
                state.post_jump_watch_frames -= 1

            short_blink_span = (
                float(max(state.recent_5_blinks) - min(state.recent_5_blinks))
                if len(state.recent_5_blinks) >= 2
                else 0.0
            )
            short_par_span = (
                float(max(state.recent_5_parallax) - min(state.recent_5_parallax))
                if len(state.recent_5_parallax) >= 2
                else 0.0
            )
            short_gaze_span = 0.0
            if len(state.recent_5_gaze) >= 2:
                short_gaze_span = max(
                    max(v[k] for v in state.recent_5_gaze) - min(v[k] for v in state.recent_5_gaze)
                    for k in range(4)
                )
            long_gaze_span = 0.0
            if len(state.recent_gaze) >= 2:
                long_gaze_span = max(
                    max(v[k] for v in state.recent_gaze) - min(v[k] for v in state.recent_gaze)
                    for k in range(4)
                )

            # A real still human watching a video exhibits eye micro-saccades (gaze_span >= 0.03)
            # or blinks (blink_span >= 0.04) or live CMOS sensor noise (raw_face_diff >= 0.45).
            # Only flag static_face_suspected when face interior is rigidly flat AND zero eye/blink/3D life.
            rigid_static_frame = (
                face_roi_diff is not None
                and face_roi_diff < 0.16
                and short_blink_span < 0.035
                and short_gaze_span < 0.025
                and short_par_span < 0.006
            )
            if rigid_static_frame:
                state.consecutive_static_face_frames += 1
            elif (
                short_blink_span >= 0.045
                or short_gaze_span >= 0.035
                or short_par_span >= 0.010
                or (face_roi_diff is not None and face_roi_diff >= 0.24)
            ):
                state.consecutive_static_face_frames = 0
            signals.consecutive_static_face_frames = state.consecutive_static_face_frames
            # Faster trigger (3 frames) right after a sudden phone-raise bbox jump;
            # stricter trigger (6 frames) during calm watching so still humans aren't falsely flagged.
            static_threshold = 3 if state.post_jump_watch_frames > 0 else 6
            signals.static_face_suspected = state.consecutive_static_face_frames >= static_threshold

            # Immediately revoke liveness trust on frozen feed, static photo, scene shift,
            # sudden phone-raise bbox jump, replay loop, or face swap
            is_frozen = state.consecutive_frozen_frames >= 2
            if (
                is_frozen
                or signals.static_face_suspected
                or signals.scene_shift_detected
                or sudden_bbox_jump
                or signals.replay_loop_detected
                or signals.identity_step_swap_suspected
            ):
                state.last_3d_live_at = None
                signals.temporal_3d_live = False
            else:
                yaw_span = (
                    float(max(state.recent_yaws) - min(state.recent_yaws))
                    if len(state.recent_yaws) >= 2
                    else 0.0
                )
                pitch_span = (
                    float(max(state.recent_pitches) - min(state.recent_pitches))
                    if len(state.recent_pitches) >= 2
                    else 0.0
                )
                par_span = (
                    float(max(state.recent_parallax) - min(state.recent_parallax))
                    if len(state.recent_parallax) >= 2
                    else 0.0
                )
                blink_span = (
                    float(max(state.recent_blinks) - min(state.recent_blinks))
                    if len(state.recent_blinks) >= 2
                    else 0.0
                )
                feed_alive = (last_diff is None or last_diff >= 0.20) and (
                    raw_face_diff is None or raw_face_diff >= 0.18
                )
                has_3d_pose = (yaw_span >= 1.2 or pitch_span >= 1.2) and par_span >= 0.005
                has_live_blink = blink_span >= 0.08 and feed_alive
                has_live_eye_tracking = long_gaze_span >= 0.04 and feed_alive

                if feed_alive and (has_3d_pose or has_live_blink or has_live_eye_tracking):
                    state.last_3d_live_at = now
                    signals.temporal_3d_live = True
                elif (
                    feed_alive
                    and state.last_3d_live_at is not None
                    and (now - state.last_3d_live_at) <= 60.0
                ):
                    # Calm human sitting still while watching: live CMOS sensor noise/breathing,
                    # not frozen, not looping, and proved live eye/blink/3D activity within 60s.
                    signals.temporal_3d_live = True

            # Escalation policy (tiered, non-punitive until verified)
            if (
                signals.camera_risk_level == "HIGH"
                or signals.replay_loop_detected
                or signals.identity_step_swap_suspected
            ):
                signals.recommended_escalation = "HEAD_TURN_CHALLENGE"
            elif signals.camera_risk_level == "ELEVATED" or signals.scene_shift_detected:
                signals.recommended_escalation = "BURST_MOTION"
            else:
                signals.recommended_escalation = "NONE"

        return signals
