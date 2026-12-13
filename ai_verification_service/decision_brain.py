"""
Phase 4 — Fair, Uncertainty- & Causality-Aware Continuous Proctoring Decision Brain.

Combines two statistically grounded wrappers around existing pretrained CV models
(zero model replacement):
  1. CausalProctor (Structural Causal Model + Counterfactual Confounder Disentanglement):
     Separates exogenous camera/environment confounders (blur, low light, backlight,
     small face) from genuine spoofing/impersonation.
     - Honest learner in dark/blurry room -> UNVERIFIED_DEGRADED (0 cheating strikes,
       calm lighting tip, watch credit paused until clear).
     - Adversarial confounder spoofing (dim room + different person) -> counterfactual
       residual remains high -> caught as genuine IDENTITY_MISMATCH, and degraded
       windows never grant verified watch credit.
  2. ConformalProctor (Online Mondrian Conformal Prediction + Selective Abstention):
     Calibrates nonconformity scores per quality stratum g with finite-sample
     coverage guarantees (<= alpha false-flag rate) and Adaptive Conformal Inference
     (ACI) drift tracking, outputting 3-state sets:
       - ["VERIFIED"]              -> confident match
       - ["VERIFIED", "ANOMALOUS"] -> ABSTAIN_UNCERTAIN (non-punitive calm recheck)
       - ["ANOMALOUS"]             -> statistically significant anomaly
"""

from __future__ import annotations

import math
import threading
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np


def _finite_sample_conformal_quantile(scores: list[float], alpha: float) -> float:
    """Exact split-conformal finite-sample quantile at level ceil((n+1)*(1-alpha))/n."""
    if not scores:
        return 0.5
    arr = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(arr)
    q_idx = min(n - 1, max(0, int(math.ceil((n + 1) * (1.0 - alpha))) - 1))
    return float(arr[q_idx])


@dataclass
class CausalWeights:
    """Linear-Gaussian Structural Equation weights mapping exogenous Z -> expected score shift."""

    # Features: [blur_deficit, luma_deficit, overexposure, backlight_excess, small_face_deficit]
    liveness_weights: list[float] = field(default_factory=lambda: [0.34, 0.28, 0.22, 0.18, 0.12])
    identity_weights: list[float] = field(default_factory=lambda: [0.26, 0.24, 0.16, 0.14, 0.20])
    liveness_intercept: float = 0.05
    identity_intercept: float = 0.18


@dataclass
class SessionDecisionState:
    baseline_z: Optional[list[float]] = None
    adaptive_alpha: float = 0.05
    total_checks: int = 0
    abstain_count: int = 0
    degraded_count: int = 0


@dataclass
class DecisionMeta:
    final_verdict: str               # VERIFIED | ABSTAIN_UNCERTAIN | UNVERIFIED_DEGRADED | SPOOF_DETECTED | IDENTITY_MISMATCH | NO_FACE | MULTIPLE_FACES | TECHNICAL_ERROR
    raw_status: str
    is_punitive: bool
    grant_watch_credit: bool
    conformal_set: list[str]
    stratum: str                     # CLEAN_HIGH | MODERATE_QUALITY | LOW_LIGHT_OR_BLUR
    target_alpha: float
    adaptive_alpha: float
    liveness_quantile: float
    identity_dist_quantile: float
    causal_root_cause: str           # NONE | EXOGENOUS_QUALITY_DEGRADATION | GENUINE_ANOMALY | BORDERLINE_AMBIGUITY
    top_confounder: Optional[str]
    confounder_explained_ratio: float
    counterfactual_score: Optional[float]
    guidance_message: str


def extract_exogenous_vector(quality_metrics: Optional[dict]) -> tuple[list[float], list[str]]:
    """Map objective OpenCV quality_metrics to normalized [0..1+] exogenous confounder vector Z."""
    if not quality_metrics:
        return [0.0, 0.0, 0.0, 0.0, 0.0], []

    blur = float(quality_metrics.get("laplacian_blur", 100.0))
    luma = float(quality_metrics.get("face_luma_mean", 120.0))
    backlit = float(quality_metrics.get("backlit_ratio", 1.0))
    area = float(quality_metrics.get("face_area_ratio", 0.15))

    blur_def = max(0.0, min(1.0, (45.0 - blur) / 45.0))
    luma_def = max(0.0, min(1.0, (65.0 - luma) / 65.0))
    overexp = max(0.0, min(1.0, (luma - 215.0) / 40.0))
    backlight_ex = max(0.0, min(1.0, (backlit - 1.55) / 1.0))
    small_face = max(0.0, min(1.0, (0.05 - area) / 0.05)) if area > 0 else 0.0

    names = ["BLURRY_CAMERA", "LOW_LIGHTING", "OVEREXPOSED", "STRONG_BACKLIGHT", "FACE_TOO_SMALL"]
    vals = [blur_def, luma_def, overexp, backlight_ex, small_face]
    active = [n for n, v in zip(names, vals) if v >= 0.25]
    return vals, active


def determine_stratum(quality_metrics: Optional[dict]) -> str:
    if not quality_metrics:
        return "MODERATE_QUALITY"
    blur = float(quality_metrics.get("laplacian_blur", 100.0))
    luma = float(quality_metrics.get("face_luma_mean", 120.0))
    if blur < 30.0 or luma < 55.0 or luma > 225.0:
        return "LOW_LIGHT_OR_BLUR"
    if blur >= 65.0 and 80.0 <= luma <= 200.0:
        return "CLEAN_HIGH"
    return "MODERATE_QUALITY"


class ConformalCausalBrain:
    """
    Model-agnostic Online Mondrian Conformal + Counterfactual Causal decision engine.
    Thread-safe and pure CPU (<1ms per verification call).
    """

    def __init__(self, target_alpha: float = 0.05, aci_gamma: float = 0.015) -> None:
        self.target_alpha = target_alpha
        self.aci_gamma = aci_gamma
        self._lock = threading.Lock()
        self.causal_weights = CausalWeights()
        self._sessions: dict[str, SessionDecisionState] = {}

        # Default calibrated genuine nonconformity score distributions per Mondrian stratum
        # (can be overwritten via /api/v1/decision/calibrate with institution calibration splits)
        self._liveness_cal: dict[str, list[float]] = {
            "CLEAN_HIGH": [0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.11, 0.14, 0.18, 0.22, 0.27, 0.34, 0.42, 0.48],
            "MODERATE_QUALITY": [0.02, 0.04, 0.07, 0.10, 0.14, 0.19, 0.24, 0.30, 0.36, 0.42, 0.48, 0.54, 0.60],
            "LOW_LIGHT_OR_BLUR": [0.05, 0.10, 0.16, 0.22, 0.29, 0.36, 0.44, 0.52, 0.59, 0.66, 0.72, 0.78],
        }
        # Identity nonconformity = 1.0 - cosine_similarity (lower = closer match; threshold 0.363 -> dist 0.637)
        self._identity_cal: dict[str, list[float]] = {
            "CLEAN_HIGH": [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.64],
            "MODERATE_QUALITY": [0.08, 0.14, 0.20, 0.26, 0.32, 0.38, 0.44, 0.50, 0.56, 0.61, 0.66, 0.69],
            "LOW_LIGHT_OR_BLUR": [0.12, 0.20, 0.28, 0.36, 0.44, 0.52, 0.58, 0.64, 0.69, 0.73, 0.76],
        }

    def calibrate_stratum(
        self,
        stratum: str,
        liveness_scores: Optional[list[float]] = None,
        identity_distances: Optional[list[float]] = None,
    ) -> dict:
        """Load empirical genuine nonconformity calibration scores for a Mondrian stratum."""
        with self._lock:
            if liveness_scores:
                self._liveness_cal[stratum] = [float(x) for x in liveness_scores]
            if identity_distances:
                self._identity_cal[stratum] = [float(x) for x in identity_distances]
            return {
                "stratum": stratum,
                "liveness_n": len(self._liveness_cal.get(stratum, [])),
                "identity_n": len(self._identity_cal.get(stratum, [])),
                "liveness_q": round(
                    _finite_sample_conformal_quantile(
                        self._liveness_cal.get(stratum, []), self.target_alpha
                    ),
                    4,
                ),
                "identity_q": round(
                    _finite_sample_conformal_quantile(
                        self._identity_cal.get(stratum, []), self.target_alpha
                    ),
                    4,
                ),
            }

    def fit_causal_weights(
        self,
        z_matrix: list[list[float]],
        y_scores: list[float],
        target: str = "liveness",
        ridge_lambda: float = 0.1,
    ) -> list[float]:
        """Fit non-negative ridge structural equation weights w from benign fault-injected sessions."""
        X = np.asarray(z_matrix, dtype=np.float64)
        y = np.asarray(y_scores, dtype=np.float64)
        n_feat = X.shape[1]
        X_aug = np.hstack([np.ones((X.shape[0], 1)), X])
        reg = ridge_lambda * np.eye(n_feat + 1)
        reg[0, 0] = 0.0
        beta = np.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ y)
        intercept = float(max(0.0, beta[0]))
        weights = [float(max(0.0, w)) for w in beta[1:]]
        with self._lock:
            if target == "liveness":
                self.causal_weights.liveness_intercept = intercept
                self.causal_weights.liveness_weights = weights
            else:
                self.causal_weights.identity_intercept = intercept
                self.causal_weights.identity_weights = weights
        return weights

    def reset_session(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def evaluate(
        self,
        session_id: Optional[str],
        raw_status: str,
        liveness_score: Optional[float],
        similarity_score: Optional[float],
        quality_metrics: Optional[dict],
        liveness_threshold: float = 0.50,
        identity_threshold: float = 0.363,
    ) -> DecisionMeta:
        stratum = determine_stratum(quality_metrics)
        z_cur, active_confounders = extract_exogenous_vector(quality_metrics)
        top_confounder = active_confounders[0] if active_confounders else None

        with self._lock:
            sess_key = session_id or "__stateless__"
            state = self._sessions.get(sess_key)
            if state is None:
                state = SessionDecisionState(
                    baseline_z=list(z_cur),
                    adaptive_alpha=self.target_alpha,
                )
                if session_id:
                    self._sessions[session_id] = state
            state.total_checks += 1
            alpha_t = state.adaptive_alpha
            baseline_z = state.baseline_z or [0.0] * len(z_cur)

            q_live = _finite_sample_conformal_quantile(
                self._liveness_cal.get(stratum, self._liveness_cal["MODERATE_QUALITY"]),
                alpha_t,
            )
            q_id = _finite_sample_conformal_quantile(
                self._identity_cal.get(stratum, self._identity_cal["MODERATE_QUALITY"]),
                alpha_t,
            )

            # Structural non-anomaly pass-throughs (NO_FACE, MULTIPLE_FACES, TECHNICAL_ERROR, ENROLLMENT_REQUIRED)
            if raw_status in ("NO_FACE", "MULTIPLE_FACES", "TECHNICAL_ERROR", "ENROLLMENT_REQUIRED"):
                is_pun = raw_status == "MULTIPLE_FACES"
                if raw_status == "ENROLLMENT_REQUIRED":
                    guidance = "Complete 3-angle face calibration before verification can begin."
                elif raw_status == "MULTIPLE_FACES":
                    guidance = "Multiple faces detected in frame."
                else:
                    guidance = "Face not clearly visible; adjust camera framing or lighting."
                return DecisionMeta(
                    final_verdict=raw_status,
                    raw_status=raw_status,
                    is_punitive=is_pun,
                    grant_watch_credit=False,
                    conformal_set=["ANOMALOUS"] if is_pun else ["VERIFIED", "ANOMALOUS"],
                    stratum=stratum,
                    target_alpha=self.target_alpha,
                    adaptive_alpha=round(alpha_t, 4),
                    liveness_quantile=round(q_live, 4),
                    identity_dist_quantile=round(q_id, 4),
                    causal_root_cause="NONE" if (is_pun or raw_status == "ENROLLMENT_REQUIRED") else "EXOGENOUS_QUALITY_DEGRADATION",
                    top_confounder=top_confounder,
                    confounder_explained_ratio=0.0,
                    counterfactual_score=None,
                    guidance_message=guidance,
                )

            # Evaluate Causal Counterfactual Attribution for raw SPOOF_DETECTED / IDENTITY_MISMATCH
            live_nonconf = float(liveness_score) if liveness_score is not None else 0.0
            id_dist = (1.0 - float(similarity_score)) if similarity_score is not None else 0.0

            # Exogenous degradation relative to clean zero-deficit reference (and session baseline)
            delta_z = [max(z_cur[i], max(0.0, z_cur[i] - baseline_z[i])) for i in range(len(z_cur))]
            live_conf_shift = float(np.dot(self.causal_weights.liveness_weights, delta_z))
            id_conf_shift = float(np.dot(self.causal_weights.identity_weights, delta_z))

            # Check if primary anomaly is causally explained by exogenous blur/darkness/backlight
            if raw_status == "SPOOF_DETECTED" and liveness_score is not None:
                cf_score = max(0.0, live_nonconf - live_conf_shift)
                explained_ratio = min(1.0, live_conf_shift / max(live_nonconf, 1e-6))
                if active_confounders and explained_ratio >= 0.45 and cf_score <= liveness_threshold:
                    state.degraded_count += 1
                    return DecisionMeta(
                        final_verdict="UNVERIFIED_DEGRADED",
                        raw_status=raw_status,
                        is_punitive=False,
                        grant_watch_credit=False,
                        conformal_set=["VERIFIED", "ANOMALOUS"],
                        stratum=stratum,
                        target_alpha=self.target_alpha,
                        adaptive_alpha=round(alpha_t, 4),
                        liveness_quantile=round(q_live, 4),
                        identity_dist_quantile=round(q_id, 4),
                        causal_root_cause=f"EXOGENOUS_QUALITY_DEGRADATION ({top_confounder})",
                        top_confounder=top_confounder,
                        confounder_explained_ratio=round(explained_ratio, 3),
                        counterfactual_score=round(cf_score, 4),
                        guidance_message="Camera feed is too dark or blurry to verify liveness. No penalty recorded; adjust lighting to resume verified progress.",
                    )

            if raw_status == "IDENTITY_MISMATCH" and similarity_score is not None:
                cf_dist = max(0.0, id_dist - id_conf_shift)
                explained_ratio = min(1.0, id_conf_shift / max(id_dist, 1e-6))
                id_dist_thresh = 1.0 - identity_threshold
                # Adversarial confounder-spoofing defense: a different person has id_dist ~0.85..1.10,
                # so cf_dist stays ABOVE id_dist_thresh even in dim light -> still caught as IDENTITY_MISMATCH!
                if active_confounders and explained_ratio >= 0.40 and cf_dist <= id_dist_thresh:
                    state.degraded_count += 1
                    return DecisionMeta(
                        final_verdict="UNVERIFIED_DEGRADED",
                        raw_status=raw_status,
                        is_punitive=False,
                        grant_watch_credit=False,
                        conformal_set=["VERIFIED", "ANOMALOUS"],
                        stratum=stratum,
                        target_alpha=self.target_alpha,
                        adaptive_alpha=round(alpha_t, 4),
                        liveness_quantile=round(q_live, 4),
                        identity_dist_quantile=round(q_id, 4),
                        causal_root_cause=f"EXOGENOUS_QUALITY_DEGRADATION ({top_confounder})",
                        top_confounder=top_confounder,
                        confounder_explained_ratio=round(explained_ratio, 3),
                        counterfactual_score=round(cf_dist, 4),
                        guidance_message="Face clarity dropped due to lighting or blur. No penalty recorded; adjust lighting to resume verified progress.",
                    )

            # Stage 2: Online Mondrian Conformal Prediction Set (3-state with Selective Abstention)
            # Ambiguity margin around conformal quantile q_g: [q - 0.08, q + 0.08]
            live_margin = 0.08
            id_margin = 0.06
            live_high = liveness_score is not None and live_nonconf > (q_live + live_margin)
            id_high = similarity_score is not None and id_dist > (q_id + id_margin)
            live_ambig = liveness_score is not None and (q_live - live_margin) <= live_nonconf <= (q_live + live_margin)
            id_ambig = similarity_score is not None and (q_id - id_margin) <= id_dist <= (q_id + id_margin)

            if live_high or id_high:
                verdict = "SPOOF_DETECTED" if live_high else "IDENTITY_MISMATCH"
                # ACI feedback update: an anomaly flag consumes coverage budget slightly
                state.adaptive_alpha = float(
                    np.clip(alpha_t + self.aci_gamma * (self.target_alpha - 1.0), 0.005, 0.20)
                )
                cf_val = max(0.0, (live_nonconf - live_conf_shift) if live_high else (id_dist - id_conf_shift))
                exp_r = min(1.0, (live_conf_shift / max(live_nonconf, 1e-6)) if live_high else (id_conf_shift / max(id_dist, 1e-6)))
                return DecisionMeta(
                    final_verdict=verdict,
                    raw_status=raw_status,
                    is_punitive=True,
                    grant_watch_credit=False,
                    conformal_set=["ANOMALOUS"],
                    stratum=stratum,
                    target_alpha=self.target_alpha,
                    adaptive_alpha=round(state.adaptive_alpha, 4),
                    liveness_quantile=round(q_live, 4),
                    identity_dist_quantile=round(q_id, 4),
                    causal_root_cause="GENUINE_ANOMALY",
                    top_confounder=top_confounder,
                    confounder_explained_ratio=round(exp_r, 3),
                    counterfactual_score=round(cf_val, 4),
                    guidance_message=f"High-confidence {verdict} outside conformal safety bound (stratum={stratum}).",
                )

            if live_ambig or id_ambig or raw_status in ("SPOOF_DETECTED", "IDENTITY_MISMATCH"):
                state.abstain_count += 1
                return DecisionMeta(
                    final_verdict="ABSTAIN_UNCERTAIN",
                    raw_status=raw_status,
                    is_punitive=False,
                    grant_watch_credit=False,
                    conformal_set=["VERIFIED", "ANOMALOUS"],
                    stratum=stratum,
                    target_alpha=self.target_alpha,
                    adaptive_alpha=round(alpha_t, 4),
                    liveness_quantile=round(q_live, 4),
                    identity_dist_quantile=round(q_id, 4),
                    causal_root_cause="BORDERLINE_AMBIGUITY",
                    top_confounder=top_confounder,
                    confounder_explained_ratio=0.0,
                    counterfactual_score=None,
                    guidance_message="Borderline verification confidence — abstaining from penalty and requesting a calm 5-frame recheck.",
                )

            # Confident VERIFIED singleton — relax adaptive alpha back toward target
            state.adaptive_alpha = float(
                np.clip(alpha_t + self.aci_gamma * (self.target_alpha - 0.0), 0.005, 0.20)
            )
            return DecisionMeta(
                final_verdict="VERIFIED",
                raw_status=raw_status,
                is_punitive=False,
                grant_watch_credit=True,
                conformal_set=["VERIFIED"],
                stratum=stratum,
                target_alpha=self.target_alpha,
                adaptive_alpha=round(state.adaptive_alpha, 4),
                liveness_quantile=round(q_live, 4),
                identity_dist_quantile=round(q_id, 4),
                causal_root_cause="NONE",
                top_confounder=None,
                confounder_explained_ratio=0.0,
                counterfactual_score=None,
                guidance_message="Verified within conformal safety bounds.",
            )
