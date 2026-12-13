"""
Fast unit tests for Phase 1 security hardening in ai_verification_service.

Mocks heavy CV/TF model weights so tests run in <1s without TensorFlow cold-boot latency.
Run with:
  proctoring_repos\.venvs\ai_service\Scripts\python.exe -m unittest ai_verification_service/test_security_unit.py -v
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from fastapi.testclient import TestClient


def _make_dummy_jpg_b64(w: int = 320, h: int = 240) -> str:
    img = np.full((h, w, 3), 128, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _sign(secret: str, body: bytes, ts: int | None = None) -> dict[str, str]:
    ts_str = str(ts if ts is not None else int(time.time()))
    sig = hmac.new(
        secret.encode("utf-8"),
        ts_str.encode("utf-8") + b"." + body,
        hashlib.sha256,
    ).hexdigest()
    return {
        "Content-Type": "application/json",
        "X-AI-Service-Timestamp": ts_str,
        "X-AI-Service-Signature": sig,
    }


class TestAIServiceHardening(unittest.TestCase):
    def setUp(self):
        from ai_verification_service import app as app_mod

        self.app_mod = app_mod
        self.fake_pipeline = MagicMock()
        self.fake_pipeline.face_landmarker = None
        self.fake_pipeline.extract_embedding.return_value = ([0.1] * 128, "")
        self.fake_pipeline.verify_frame.return_value = SimpleNamespace(
            status="VERIFIED",
            verified=True,
            face_count=1,
            bbox=[0.1, 0.1, 0.3, 0.3],
            is_live=True,
            liveness_score=0.05,
            blink_score=0.0,
            identity_matched=True,
            similarity_score=0.85,
            head_pose_warning=None,
            eye_gaze_warning=None,
            reason="Verification passed.",
        )

    def test_hmac_auth_rejects_unsigned_and_accepts_signed(self):
        with patch.dict(os.environ, {"AI_SERVICE_SHARED_SECRET": "super-secret-key"}):
            with patch.object(self.app_mod, "get_pipeline", return_value=self.fake_pipeline):
                client = TestClient(self.app_mod.app)
                payload = {"image_base64": _make_dummy_jpg_b64()}
                body = json.dumps(payload, separators=(",", ":")).encode("utf-8")

                # Missing headers -> 401
                r_unauth = client.post("/api/v1/extract-embedding", content=body)
                self.assertEqual(r_unauth.status_code, 401)

                # Tampered signature -> 401
                bad_headers = _sign("wrong-secret", body)
                r_bad = client.post(
                    "/api/v1/extract-embedding", content=body, headers=bad_headers
                )
                self.assertEqual(r_bad.status_code, 401)

                # Expired timestamp -> 401
                old_headers = _sign("super-secret-key", body, ts=int(time.time()) - 300)
                r_old = client.post(
                    "/api/v1/extract-embedding", content=body, headers=old_headers
                )
                self.assertEqual(r_old.status_code, 401)

                # Valid signature -> 200
                ok_headers = _sign("super-secret-key", body)
                r_ok = client.post(
                    "/api/v1/extract-embedding", content=body, headers=ok_headers
                )
                self.assertEqual(r_ok.status_code, 200)
                self.assertTrue(r_ok.json()["ok"])

    def test_invalid_reference_embedding_rejected_with_422(self):
        with patch.dict(os.environ, {"AI_SERVICE_SHARED_SECRET": ""}):
            with patch.object(self.app_mod, "get_pipeline", return_value=self.fake_pipeline):
                client = TestClient(self.app_mod.app)
                r_short = client.post(
                    "/api/v1/verify",
                    json={
                        "image_base64": _make_dummy_jpg_b64(),
                        "reference_embedding": [0.1] * 10,
                    },
                )
                self.assertEqual(r_short.status_code, 422)

    def test_dev_sandbox_gated_in_prod(self):
        with patch.dict(
            os.environ,
            {
                "AI_SERVICE_ENV": "prod",
                "AI_SERVICE_SHARED_SECRET": "prod-secret",
                "AI_SANDBOX_ENABLED": "false",
            },
        ):
            with patch.object(self.app_mod, "get_pipeline", return_value=self.fake_pipeline):
                client = TestClient(self.app_mod.app)
                r = client.get("/dev-sandbox")
                self.assertEqual(r.status_code, 404)

    def test_adapter_fails_closed_on_yunet_miss_and_ignores_client_motion_detected(self):
        from ai_verification_service.adapters import ProctoringPipelineAdapter
        from ai_verification_service.decision_brain import ConformalCausalBrain

        adapter = ProctoringPipelineAdapter.__new__(ProctoringPipelineAdapter)
        adapter.liveness_threshold = 0.50
        adapter.identity_threshold = 0.363
        adapter._inference_lock = threading.Lock()
        adapter.crop_face_for_liveness = False
        adapter.face_landmarker = None
        adapter.decision_brain = ConformalCausalBrain(target_alpha=0.05)

        bb = SimpleNamespace(origin_x=50, origin_y=40, width=100, height=100)
        adapter.face_detector = MagicMock()
        adapter.face_detector.detect.return_value = SimpleNamespace(
            detections=[SimpleNamespace(bounding_box=bb)]
        )

        # 1. Spoof score high + client sends motion_detected=True -> MUST still be SPOOF_DETECTED
        adapter.liveness_detector = MagicMock()
        adapter.liveness_detector.predict.return_value = SimpleNamespace(
            score=0.95, is_live=False
        )
        adapter.yunet = MagicMock()
        adapter.yunet.detect.return_value = (1, np.zeros((1, 15), dtype=np.float32))
        adapter.sface = MagicMock()
        adapter.sface.alignCrop.return_value = np.zeros((112, 112, 3), dtype=np.uint8)
        adapter.sface.feature.return_value = np.ones((1, 128), dtype=np.float32)
        adapter.sface.match.return_value = 0.90

        img = np.full((240, 320, 3), 120, dtype=np.uint8)
        res_spoof = adapter.verify_frame(
            img,
            reference_embedding=[0.1] * 128,
            liveness_mode="hybrid",
            motion_detected=True,
        )
        self.assertEqual(res_spoof.status, "SPOOF_DETECTED")
        self.assertFalse(res_spoof.verified)

        # 2. BlazeFace finds face, live passes, but YuNet returns NO_FACE -> MUST fail closed (TECHNICAL_ERROR, never VERIFIED)
        adapter.liveness_detector.predict.return_value = SimpleNamespace(
            score=0.05, is_live=True
        )
        adapter.yunet.detect.return_value = (0, None)
        res_miss = adapter.verify_frame(
            img,
            reference_embedding=[0.1] * 128,
            check_liveness=True,
            check_identity=True,
        )
        self.assertEqual(res_miss.status, "TECHNICAL_ERROR")
        self.assertFalse(res_miss.verified)
        self.assertIsNone(res_miss.identity_matched)


if __name__ == "__main__":
    unittest.main()
