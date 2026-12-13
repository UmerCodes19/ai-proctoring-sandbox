"""
Pure-OpenCV camera quality metrics and pre-flight readiness evaluation.

Measures objective physical image quality (sharpness, luminance, contrast,
framing, face size) without storing raw images or treating poor camera quality
as evidence of misconduct.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class QualityMetrics:
    laplacian_blur: float
    face_luma_mean: float
    face_luma_contrast: float
    frame_luma_mean: float
    backlit_ratio: float
    face_area_ratio: float
    center_offset: float
    quality_ok: bool
    issues: list[str]


def compute_quality_metrics(
    image_bgr: np.ndarray,
    norm_bbox: Optional[list[float]] = None,
) -> QualityMetrics:
    """Compute fast (<3ms CPU) objective image quality metrics on a BGR frame."""
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    frame_luma = float(np.mean(gray))

    if norm_bbox and len(norm_bbox) == 4:
        bx, by, bw, bh = norm_bbox
        x1 = max(0, int(bx * w))
        y1 = max(0, int(by * h))
        x2 = min(w, int((bx + bw) * w))
        y2 = min(h, int((by + bh) * h))
        roi = gray[y1:y2, x1:x2] if (x2 - x1) >= 16 and (y2 - y1) >= 16 else gray
        face_area_ratio = float(max(0.0, bw * bh))
        cx = bx + bw * 0.5
        cy = by + bh * 0.5
        center_offset = float(((cx - 0.5) ** 2 + (cy - 0.5) ** 2) ** 0.5)
    else:
        roi = gray
        face_area_ratio = 0.0
        center_offset = 1.0

    lap_var = float(cv2.Laplacian(roi, cv2.CV_64F).var())
    face_luma = float(np.mean(roi))
    face_contrast = float(np.std(roi))
    backlit_ratio = float(frame_luma / max(face_luma, 1.0))

    issues: list[str] = []
    if lap_var < 25.0:
        issues.append("BLURRY_CAMERA")
    if face_luma < 45.0:
        issues.append("LOW_LIGHTING")
    elif face_luma > 235.0:
        issues.append("OVEREXPOSED")
    if backlit_ratio > 1.85 and face_luma < 85.0:
        issues.append("STRONG_BACKLIGHT")
    if norm_bbox is not None and face_area_ratio < 0.03:
        issues.append("FACE_TOO_SMALL")
    if norm_bbox is not None and center_offset > 0.35:
        issues.append("FACE_OFF_CENTER")

    return QualityMetrics(
        laplacian_blur=round(lap_var, 2),
        face_luma_mean=round(face_luma, 2),
        face_luma_contrast=round(face_contrast, 2),
        frame_luma_mean=round(frame_luma, 2),
        backlit_ratio=round(backlit_ratio, 3),
        face_area_ratio=round(face_area_ratio, 4),
        center_offset=round(center_offset, 4),
        quality_ok=len(issues) == 0,
        issues=issues,
    )


def compute_frame_diff_score(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Mean absolute pixel difference (0..255) between two downsampled grayscale frames."""
    ga = cv2.resize(cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY), (160, 120))
    gb = cv2.resize(cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY), (160, 120))
    return float(np.mean(cv2.absdiff(ga, gb)))
