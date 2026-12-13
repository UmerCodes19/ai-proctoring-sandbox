"""
Unit tests for Phase 2 Live Camera & Motion Integrity modules:
  - camera_quality.py (blur, low light, backlight, framing)
  - pose_gaze.py (3D solvePnP yaw/pitch/roll + both-eyes gaze)
  - burst_motion.py (static photo, planar 2D motion, live 3D motion, active head-turn)
  - session_memory.py (dHash replay loop, identity step-swap, scene continuity, virtual cam / hot-swap)
  - FastAPI endpoints (/api/v1/readiness, /api/v1/verify-burst, /api/v1/session/reset)
"""

from __future__ import annotations

import base64
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from ai_verification_service.burst_motion import evaluate_burst_motion
from ai_verification_service.camera_quality import compute_quality_metrics
from ai_verification_service.pose_gaze import (
    HeadPose3D,
    estimate_head_pose_3d,
    evaluate_both_eyes_gaze,
)
from ai_verification_service.session_memory import SessionMemoryStore


def _make_textured_frame(seed: int, brightness: int = 130, shift_x: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = rng.integers(
        max(0, brightness - 35), min(255, brightness + 35), size=(240, 320, 3), dtype=np.uint8
    )
    if shift_x:
        img = np.roll(img, shift_x, axis=1)
    return img


def _make_fake_landmarks(nose_x: float = 0.50, nose_y: float = 0.50):
    lms = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(478)]
    lms[1] = SimpleNamespace(x=nose_x, y=nose_y, z=0.0)      # nose tip
    lms[152] = SimpleNamespace(x=0.50, y=0.75, z=0.0)        # chin
    lms[33] = SimpleNamespace(x=0.38, y=0.40, z=0.0)         # left eye outer
    lms[263] = SimpleNamespace(x=0.62, y=0.40, z=0.0)        # right eye outer
    lms[61] = SimpleNamespace(x=0.43, y=0.63, z=0.0)         # left mouth
    lms[291] = SimpleNamespace(x=0.57, y=0.63, z=0.0)        # right mouth
    lms[234] = SimpleNamespace(x=0.30, y=0.50, z=0.0)        # left cheek
    lms[454] = SimpleNamespace(x=0.70, y=0.50, z=0.0)        # right cheek
    return lms


def _encode_jpg_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


class TestPhase2Modules(unittest.TestCase):
    def test_camera_quality_flags_dark_and_blurry(self):
        dark = np.full((240, 320, 3), 12, dtype=np.uint8)
        q_dark = compute_quality_metrics(dark, [0.3, 0.2, 0.4, 0.5])
        self.assertFalse(q_dark.quality_ok)
        self.assertIn("LOW_LIGHTING", q_dark.issues)
        self.assertIn("BLURRY_CAMERA", q_dark.issues)

        sharp = _make_textured_frame(seed=1, brightness=135)
        q_ok = compute_quality_metrics(sharp, [0.3, 0.25, 0.4, 0.5])
        self.assertTrue(q_ok.quality_ok, q_ok.issues)

    def test_3d_head_pose_and_both_eyes_gaze(self):
        frontal = _make_fake_landmarks(nose_x=0.50, nose_y=0.50)
        pose = estimate_head_pose_3d(frontal, 640, 480)
        self.assertIsInstance(pose, HeadPose3D)
        self.assertLess(abs(pose.yaw_deg), 20.0)

        # Mild downward glance (looking at laptop screen/notes) should NOT trigger warning
        bs_mild_down = [
            SimpleNamespace(category_name="eyeLookDownLeft", score=0.72),
            SimpleNamespace(category_name="eyeLookDownRight", score=0.70),
        ]
        warn_mild, _ = evaluate_both_eyes_gaze(bs_mild_down)
        self.assertIsNone(warn_mild)

        # Strong downward gaze (> 0.82) triggers advisory indicator
        bs_down = [
            SimpleNamespace(category_name="eyeLookDownLeft", score=0.88),
            SimpleNamespace(category_name="eyeLookDownRight", score=0.86),
        ]
        warn, scores = evaluate_both_eyes_gaze(bs_down)
        self.assertEqual(warn, "Eyes Oriented Down")
        self.assertGreater(scores["down"], 0.82)

    def test_burst_motion_catches_static_photo_and_verifies_head_turn(self):
        static_frame = _make_textured_frame(seed=42, brightness=130)
        static_lms = _make_fake_landmarks(0.50, 0.50)
        static_pose = HeadPose3D(yaw_deg=1.0, pitch_deg=0.5, roll_deg=0.0)

        res_static = evaluate_burst_motion(
            frames_bgr=[static_frame.copy() for _ in range(4)],
            poses=[static_pose] * 4,
            landmarks_list=[static_lms] * 4,
            blink_scores=[0.05] * 4,
        )
        self.assertFalse(res_static.live_motion_verified)
        self.assertIn("STATIC_FEED", res_static.flags)

        # Active 3D head-turn RIGHT challenge
        frames_turn = [_make_textured_frame(seed=10 + i, brightness=130) for i in range(4)]
        poses_turn = [
            HeadPose3D(yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0),
            HeadPose3D(yaw_deg=6.0, pitch_deg=0.2, roll_deg=0.0),
            HeadPose3D(yaw_deg=14.5, pitch_deg=0.5, roll_deg=0.0),
            HeadPose3D(yaw_deg=18.0, pitch_deg=0.3, roll_deg=0.0),
        ]
        lms_turn = [
            _make_fake_landmarks(0.50 + i * 0.03, 0.50) for i in range(4)
        ]
        res_turn = evaluate_burst_motion(
            frames_bgr=frames_turn,
            poses=poses_turn,
            landmarks_list=lms_turn,
            blink_scores=[0.05, 0.1, 0.4, 0.05],
            challenge_direction="right",
        )
        self.assertTrue(res_turn.live_motion_verified)
        self.assertTrue(res_turn.challenge_passed)

    def test_session_memory_detects_replay_loop_identity_swap_scene_shift_and_vcam(self):
        store = SessionMemoryStore(ttl_seconds=600)
        # Create 3 visually distinct 2D-textured frames so dHash values are genuinely distinct
        f_a = _make_textured_frame(seed=101, brightness=130)
        f_b = _make_textured_frame(seed=202, brightness=130)
        f_c = _make_textured_frame(seed=303, brightness=130)

        emb_student_a = [1.0] + [0.0] * 127
        emb_student_b = [0.0, 1.0] + [0.0] * 126

        # Baseline normal frames + OBS virtual camera label
        s1 = store.evaluate_and_update(
            "sess-1", f_a, [0.35, 0.25, 0.3, 0.4], emb_student_a, 0.9, True,
            {"label": "OBS Virtual Camera", "device_id": "dev-1"},
        )
        self.assertEqual(s1.camera_risk_level, "ELEVATED")
        self.assertIn("VIRTUAL_CAM_LABEL", s1.camera_risk_reasons)

        store.evaluate_and_update(
            "sess-1", f_b, [0.35, 0.25, 0.3, 0.4], emb_student_a, 0.88, True,
            {"label": "OBS Virtual Camera", "device_id": "dev-1"},
        )
        store.evaluate_and_update(
            "sess-1", f_c, [0.35, 0.25, 0.3, 0.4], emb_student_a, 0.87, True,
            {"label": "OBS Virtual Camera", "device_id": "dev-1"},
        )
        # Repeat f_a, then f_b -> 2 consecutive loop hits!
        store.evaluate_and_update(
            "sess-1", f_a, [0.35, 0.25, 0.3, 0.4], emb_student_a, 0.88, True,
            {"label": "OBS Virtual Camera", "device_id": "dev-1"},
        )
        s_loop = store.evaluate_and_update(
            "sess-1", f_b, [0.35, 0.25, 0.3, 0.4], emb_student_b, 0.12, True,
            {"label": "Integrated Webcam", "device_id": "dev-2"},
        )
        self.assertTrue(s_loop.replay_loop_detected)
        self.assertTrue(s_loop.identity_step_swap_suspected)
        self.assertIn("CAMERA_HOT_SWAP", s_loop.camera_risk_reasons)
        self.assertEqual(s_loop.camera_risk_level, "HIGH")
        self.assertEqual(s_loop.recommended_escalation, "HEAD_TURN_CHALLENGE")

    def test_phase2_fastapi_endpoints(self):
        from ai_verification_service import app as app_mod
        from ai_verification_service.adapters import PipelineResult

        fake_pipeline = MagicMock()
        fake_pipeline.check_readiness.return_value = {
            "ready": True,
            "face_count": 1,
            "checks": {"single_face": True, "lighting_ok": True},
            "issues": [],
        }
        fake_pipeline.verify_burst.return_value = PipelineResult(
            status="VERIFIED",
            verified=True,
            face_count=1,
            bbox=[0.2, 0.2, 0.4, 0.4],
            is_live=True,
            liveness_score=0.02,
            blink_score=0.1,
            identity_matched=True,
            similarity_score=0.92,
            head_pose_warning=None,
            eye_gaze_warning=None,
            reason="Verification passed.",
            pose_3d={"yaw_deg": 2.0, "pitch_deg": 0.5, "roll_deg": 0.1, "warning": None},
            gaze_scores={"left": 0.1, "right": 0.1, "up": 0.05, "down": 0.1},
            quality_metrics={"quality_ok": True, "issues": []},
            temporal_signals={"replay_loop_detected": False, "camera_risk_level": "LOW"},
            burst_motion={"live_motion_verified": True, "yaw_span_deg": 14.2},
        )
        fake_pipeline.session_memory = MagicMock()

        with patch.object(app_mod, "get_pipeline", return_value=fake_pipeline):
            client = TestClient(app_mod.app)
            b64 = _encode_jpg_b64(_make_textured_frame(seed=7))

            r1 = client.post("/api/v1/readiness", json={"frames_base64": [b64, b64]})
            self.assertEqual(r1.status_code, 200)
            self.assertTrue(r1.json()["ready"])

            r2 = client.post(
                "/api/v1/verify-burst",
                json={
                    "frames_base64": [b64, b64, b64],
                    "session_id": "s-1",
                    "challenge_direction": "left",
                },
            )
            self.assertEqual(r2.status_code, 200)
            self.assertTrue(r2.json()["verified"])
            self.assertTrue(r2.json()["burst_motion"]["live_motion_verified"])

            r3 = client.post("/api/v1/session/reset", json={"session_id": "s-1"})
            self.assertEqual(r3.status_code, 200)
            fake_pipeline.session_memory.reset.assert_called_once_with("s-1")

    def test_3d_burst_recovers_passive_cnn_false_positive_but_blocks_impostor(self):
        import threading
        from ai_verification_service.adapters import PipelineResult, ProctoringPipelineAdapter
        from ai_verification_service.burst_motion import BurstMotionResult

        adapter = ProctoringPipelineAdapter.__new__(ProctoringPipelineAdapter)
        adapter._inference_lock = threading.Lock()
        adapter.face_landmarker = None

        frames = [_make_textured_frame(seed=30 + i) for i in range(4)]
        live_3d_burst = BurstMotionResult(
            frame_count=4,
            mean_pixel_diff=8.5,
            yaw_span_deg=6.2,
            pitch_span_deg=2.1,
            parallax_delta=0.032,
            blink_delta=0.35,
            live_motion_verified=True,
            flags=[],
            reason="Natural 3D micro-motion verified.",
        )

        # 1. Honest user with glasses/DroidCam: CNN flags spoof, but identity matches + real 3D parallax -> RECOVERS
        cnn_fp = PipelineResult(
            status="SPOOF_DETECTED",
            verified=False,
            face_count=1,
            is_live=False,
            liveness_score=0.98,
            identity_matched=True,
            similarity_score=0.88,
            reason="Presentation attack / spoof detected.",
            decision_meta={"final_verdict": "SPOOF_DETECTED", "is_punitive": True, "grant_watch_credit": False},
        )
        with patch("ai_verification_service.adapters.evaluate_burst_motion", return_value=live_3d_burst):
            with patch.object(adapter, "verify_frame", return_value=cnn_fp):
                res_ok = adapter.verify_burst(frames, reference_embedding=[0.1] * 128, check_identity=True)
                self.assertEqual(res_ok.status, "VERIFIED")
                self.assertTrue(res_ok.verified)
                self.assertFalse(res_ok.decision_meta["is_punitive"])

        # 2. Impostor with 3D motion: identity_matched=False -> MUST NOT recover
        impostor_res = PipelineResult(
            status="SPOOF_DETECTED",
            verified=False,
            face_count=1,
            is_live=False,
            liveness_score=0.98,
            identity_matched=False,
            similarity_score=0.10,
            reason="Presentation attack / spoof detected.",
        )
        with patch("ai_verification_service.adapters.evaluate_burst_motion", return_value=live_3d_burst):
            with patch.object(adapter, "verify_frame", return_value=impostor_res):
                res_bad = adapter.verify_burst(frames, reference_embedding=[0.1] * 128, check_identity=True)
                self.assertEqual(res_bad.status, "SPOOF_DETECTED")
                self.assertFalse(res_bad.verified)

    def test_pre_enrollment_blocks_verified_and_calibrated_enrollment_checks_3d_angles(self):
        import threading
        from ai_verification_service.adapters import ProctoringPipelineAdapter
        from ai_verification_service.decision_brain import ConformalCausalBrain
        from ai_verification_service.pose_gaze import HeadPose3D

        adapter = ProctoringPipelineAdapter.__new__(ProctoringPipelineAdapter)
        adapter._inference_lock = threading.Lock()
        adapter.liveness_threshold = 0.50
        adapter.identity_threshold = 0.363
        adapter.crop_face_for_liveness = True
        adapter.decision_brain = ConformalCausalBrain()
        adapter.face_landmarker = MagicMock()

        bb = SimpleNamespace(origin_x=40, origin_y=30, width=100, height=100)
        adapter.face_detector = MagicMock()
        adapter.face_detector.detect.return_value = SimpleNamespace(
            detections=[SimpleNamespace(bounding_box=bb)]
        )
        adapter.liveness_detector = MagicMock()
        adapter.liveness_detector.predict.return_value = SimpleNamespace(score=0.05, is_live=True)

        # 1. Pre-enrollment: check_identity=True with reference_embedding=None -> ENROLLMENT_REQUIRED (never VERIFIED)
        adapter.face_landmarker.detect.return_value = SimpleNamespace(face_landmarks=[], face_blendshapes=[])
        res_pre = adapter.verify_frame(
            _make_textured_frame(seed=40),
            reference_embedding=None,
            check_liveness=True,
            check_identity=True,
            check_gaze_pose=False,
        )
        self.assertEqual(res_pre.status, "ENROLLMENT_REQUIRED")
        self.assertFalse(res_pre.verified)
        self.assertFalse(res_pre.decision_meta["grant_watch_credit"])

        # 2. Calibrated enrollment rejects flat/non-rotating photo
        frames = [_make_textured_frame(seed=50 + i) for i in range(3)]
        flat_lm = {1: SimpleNamespace(x=0.50, y=0.50), 234: SimpleNamespace(x=0.25, y=0.50), 454: SimpleNamespace(x=0.75, y=0.50)}
        adapter.face_landmarker.detect.return_value = SimpleNamespace(face_landmarks=[flat_lm])
        emb_same = [1.0] + [0.0] * 127
        with patch.object(adapter, "_extract_embedding_with_count", return_value=(emb_same, "", 1)):
            with patch(
                "ai_verification_service.adapters.estimate_head_pose_3d",
                return_value=HeadPose3D(yaw_deg=1.0, pitch_deg=0.0, roll_deg=0.0),
            ):
                rej = adapter.enroll_calibrated(frames, pose_labels=["front", "left", "right"])
                self.assertFalse(rej["ok"])
                self.assertIn("INSUFFICIENT_HEAD_ROTATION", rej["issues"])
                self.assertIn("FLAT_2D_PHOTO_SUSPECT", rej["issues"])

        # 3. Calibrated enrollment accepts clear 3-angle live turn and returns normalized 128-d centroid
        lms_3 = [
            {1: SimpleNamespace(x=0.50, y=0.50), 234: SimpleNamespace(x=0.25, y=0.50), 454: SimpleNamespace(x=0.75, y=0.50)},
            {1: SimpleNamespace(x=0.40, y=0.50), 234: SimpleNamespace(x=0.25, y=0.50), 454: SimpleNamespace(x=0.75, y=0.50)},
            {1: SimpleNamespace(x=0.60, y=0.50), 234: SimpleNamespace(x=0.25, y=0.50), 454: SimpleNamespace(x=0.75, y=0.50)},
        ]
        poses_3 = [
            HeadPose3D(yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0),
            HeadPose3D(yaw_deg=-16.0, pitch_deg=0.0, roll_deg=0.0),
            HeadPose3D(yaw_deg=16.0, pitch_deg=0.0, roll_deg=0.0),
        ]
        adapter.face_landmarker.detect.side_effect = [
            SimpleNamespace(face_landmarks=[lm]) for lm in lms_3
        ]
        with patch.object(adapter, "_extract_embedding_with_count", return_value=(emb_same, "", 1)):
            with patch("ai_verification_service.adapters.estimate_head_pose_3d", side_effect=poses_3):
                ok_res = adapter.enroll_calibrated(frames, pose_labels=["front", "left", "right"])
                self.assertTrue(ok_res["ok"], ok_res)
                self.assertEqual(len(ok_res["embedding"]), 128)
                self.assertGreaterEqual(ok_res["yaw_span_deg"], 14.0)

        # 4. Interactive step-check gates each angle until real pose matches
        adapter.face_landmarker.detect.side_effect = None
        adapter.face_landmarker.detect.return_value = SimpleNamespace(face_landmarks=[flat_lm])
        with patch(
            "ai_verification_service.adapters.estimate_head_pose_3d",
            return_value=HeadPose3D(yaw_deg=1.5, pitch_deg=0.0, roll_deg=0.0),
        ):
            s_front = adapter.check_enrollment_step(frames[0], target_pose="front")
            self.assertTrue(s_front["matched"])
            # Same straight head MUST NOT pass side_1
            s_side1_fail = adapter.check_enrollment_step(frames[0], target_pose="side_1", front_yaw_deg=1.5)
            self.assertFalse(s_side1_fail["matched"])

        with patch(
            "ai_verification_service.adapters.estimate_head_pose_3d",
            return_value=HeadPose3D(yaw_deg=-15.0, pitch_deg=0.0, roll_deg=0.0),
        ):
            s_side1_ok = adapter.check_enrollment_step(frames[1], target_pose="side_1", front_yaw_deg=1.5)
            self.assertTrue(s_side1_ok["matched"])
            self.assertEqual(s_side1_ok["side_sign"], -1)
            # Turning same direction MUST NOT pass side_2
            s_side2_fail = adapter.check_enrollment_step(frames[1], target_pose="side_2", front_yaw_deg=1.5, first_side_sign=-1)
            self.assertFalse(s_side2_fail["matched"])

        with patch(
            "ai_verification_service.adapters.estimate_head_pose_3d",
            return_value=HeadPose3D(yaw_deg=16.0, pitch_deg=0.0, roll_deg=0.0),
        ):
            s_side2_ok = adapter.check_enrollment_step(frames[2], target_pose="side_2", front_yaw_deg=1.5, first_side_sign=-1)
            self.assertTrue(s_side2_ok["matched"])


if __name__ == "__main__":
    unittest.main()
