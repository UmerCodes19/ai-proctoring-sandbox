"""
Unit & HTTP tests for Phase 4 Fair AI Decision Brain (ConformalProctor + CausalProctor).
"""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from fastapi.testclient import TestClient

from ai_verification_service.decision_brain import ConformalCausalBrain


class TestPhase4ConformalCausalBrain(unittest.TestCase):
    def test_causal_proctor_reclassifies_dark_blurry_false_alarm_to_unverified_degraded(self):
        brain = ConformalCausalBrain(target_alpha=0.05)
        dark_blurry_quality = {
            "laplacian_blur": 10.0,
            "face_luma_mean": 22.0,
            "backlit_ratio": 1.1,
            "face_area_ratio": 0.12,
        }
        # Honest student in dark blurry room gets raw SPOOF_DETECTED (score 0.58)
        dm = brain.evaluate(
            session_id="s-dark",
            raw_status="SPOOF_DETECTED",
            liveness_score=0.58,
            similarity_score=0.72,
            quality_metrics=dark_blurry_quality,
        )
        self.assertEqual(dm.final_verdict, "UNVERIFIED_DEGRADED")
        self.assertFalse(dm.is_punitive)
        self.assertFalse(dm.grant_watch_credit)
        self.assertIn("EXOGENOUS_QUALITY_DEGRADATION", dm.causal_root_cause)
        self.assertGreaterEqual(dm.confounder_explained_ratio, 0.45)

    def test_adversarial_confounder_spoofing_still_catches_different_person(self):
        brain = ConformalCausalBrain(target_alpha=0.05)
        dark_blurry_quality = {
            "laplacian_blur": 12.0,
            "face_luma_mean": 25.0,
            "backlit_ratio": 1.0,
            "face_area_ratio": 0.12,
        }
        # Attacker intentionally turns off lights AND swaps seats with a different person (sim = 0.05 -> dist = 0.95)
        dm = brain.evaluate(
            session_id="s-attack",
            raw_status="IDENTITY_MISMATCH",
            liveness_score=0.08,
            similarity_score=0.05,
            quality_metrics=dark_blurry_quality,
        )
        # Counterfactual residual remains well above identity distance threshold -> still caught!
        self.assertNotEqual(dm.final_verdict, "VERIFIED")
        self.assertNotEqual(dm.final_verdict, "UNVERIFIED_DEGRADED")
        self.assertFalse(dm.grant_watch_credit)

    def test_conformal_selective_abstention_on_borderline_clean_frame(self):
        brain = ConformalCausalBrain(target_alpha=0.05)
        clean_q = {
            "laplacian_blur": 120.0,
            "face_luma_mean": 130.0,
            "backlit_ratio": 1.0,
            "face_area_ratio": 0.18,
        }
        # Score right on conformal quantile boundary (~0.48) -> ABSTAIN_UNCERTAIN (non-punitive!)
        dm = brain.evaluate(
            session_id="s-border",
            raw_status="VERIFIED",
            liveness_score=0.47,
            similarity_score=0.80,
            quality_metrics=clean_q,
        )
        self.assertEqual(dm.final_verdict, "ABSTAIN_UNCERTAIN")
        self.assertEqual(dm.conformal_set, ["VERIFIED", "ANOMALOUS"])
        self.assertFalse(dm.is_punitive)
        self.assertFalse(dm.grant_watch_credit)

    def test_finite_sample_conformal_calibration_bounds_empirical_fpr(self):
        rng = np.random.default_rng(2026)
        cal_scores = rng.beta(1.5, 10.0, size=200).tolist()
        test_scores = rng.beta(1.5, 10.0, size=300).tolist()

        brain = ConformalCausalBrain(target_alpha=0.05, aci_gamma=0.0)
        cal_info = brain.calibrate_stratum("CLEAN_HIGH", liveness_scores=cal_scores)
        self.assertEqual(cal_info["liveness_n"], 200)

        clean_q = {"laplacian_blur": 120.0, "face_luma_mean": 130.0, "backlit_ratio": 1.0, "face_area_ratio": 0.2}
        punitive_flags = 0
        for s in test_scores:
            dm = brain.evaluate(
                session_id=None,
                raw_status="VERIFIED" if s <= 0.50 else "SPOOF_DETECTED",
                liveness_score=s,
                similarity_score=0.85,
                quality_metrics=clean_q,
            )
            if dm.is_punitive:
                punitive_flags += 1
        empirical_fpr = punitive_flags / len(test_scores)
        self.assertLessEqual(empirical_fpr, 0.05)

    def test_fit_causal_weights_and_fastapi_calibrate_endpoint(self):
        from ai_verification_service import app as app_mod

        brain = ConformalCausalBrain()
        z_mat = [[0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0, 0.0]]
        y_vals = [0.05, 0.40, 0.35, 0.70]
        w = brain.fit_causal_weights(z_mat, y_vals, target="liveness")
        self.assertGreater(w[0], 0.2)
        self.assertGreater(w[1], 0.2)

        fake_pipeline = MagicMock()
        fake_pipeline.decision_brain = brain
        with patch.object(app_mod, "get_pipeline", return_value=fake_pipeline):
            client = TestClient(app_mod.app)
            r = client.post(
                "/api/v1/decision/calibrate",
                json={
                    "stratum": "CLEAN_HIGH",
                    "liveness_scores": [0.02, 0.05, 0.10, 0.15, 0.20],
                    "identity_distances": [0.10, 0.20, 0.30, 0.40, 0.50],
                },
            )
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["liveness_n"], 5)


if __name__ == "__main__":
    unittest.main()
