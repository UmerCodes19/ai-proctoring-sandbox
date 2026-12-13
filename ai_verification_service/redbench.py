"""
Phase 5: ProctorRedBench — Automated Adversarial & Fairness Benchmark Suite.

Runs 15 deterministic, reproducible scenarios across Phases 1-5 directly against
the live Ed-Watch AI proctoring modules (zero external API keys, CPU-only):
  - Phase 1: Client motion_detected bypass, YuNet NO_FACE fail-open bypass
  - Phase 2: Static feed, planar 2D waving photo, failed 3D head-turn challenge,
             dHash replay loop, mid-session seat swap, OBS virtual cam + hot-swap
  - Phase 3: Multi-tab LeaseFence takeover, forward skip (+60s), 2.5x speed hack,
             JS clock dilation / background rAF throttle / IOv2 occlusion
  - Phase 4: Benign dark/blurry false-alarm suppression (CausalProctor),
             adversarial dim/blurry impersonation (still caught!)
  - Phase 5: Merkle audit tamper detection + GDPR benign-window cryptographic erasure

CLI usage:
  proctoring_repos/.venvs/ai_service/Scripts/python.exe ai_verification_service/redbench.py
"""

from __future__ import annotations

import copy
import json
import sys
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from unittest.mock import MagicMock

import numpy as np

# Allow running both as `python ai_verification_service/redbench.py` and as package import
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ai_verification_service.adapters import ProctoringPipelineAdapter
from ai_verification_service.audit_log import RedactableAuditLog
from ai_verification_service.burst_motion import evaluate_burst_motion
from ai_verification_service.decision_brain import ConformalCausalBrain
from ai_verification_service.pose_gaze import HeadPose3D
from ai_verification_service.session_memory import SessionMemoryStore
from ai_verification_service.watch_integrity import WatchIntegrityStore


@dataclass
class BenchmarkScenarioResult:
    id: str
    phase: str
    category: str  # ATTACK | BENIGN_FAIRNESS | AUDIT_INTEGRITY
    name: str
    baseline_behavior: str
    defended_behavior: str
    passed: bool
    latency_ms: float


def _make_textured_frame(seed: int, size: int = 128) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(20, 235, size=(size, size, 3), dtype=np.uint8)


def _make_fake_landmarks(nose_x: float = 0.50) -> dict[int, SimpleNamespace]:
    return {
        1: SimpleNamespace(x=nose_x, y=0.50),
        234: SimpleNamespace(x=0.25, y=0.50),
        454: SimpleNamespace(x=0.75, y=0.50),
    }


def _make_minimal_adapter_for_p1(
    *,
    spoof_score: float = 0.92,
    yunet_faces: int = 1,
) -> ProctoringPipelineAdapter:
    adapter = ProctoringPipelineAdapter.__new__(ProctoringPipelineAdapter)
    adapter._inference_lock = threading.Lock()
    adapter.liveness_threshold = 0.50
    adapter.identity_threshold = 0.363
    adapter.crop_face_for_liveness = False
    adapter.session_memory = SessionMemoryStore()
    adapter.decision_brain = ConformalCausalBrain()
    adapter.face_landmarker = None

    bb = SimpleNamespace(origin_x=30, origin_y=20, width=70, height=70)
    adapter.face_detector = MagicMock()
    adapter.face_detector.detect.return_value = SimpleNamespace(
        detections=[SimpleNamespace(bounding_box=bb)]
    )
    adapter.liveness_detector = MagicMock()
    adapter.liveness_detector.predict.return_value = SimpleNamespace(
        score=spoof_score,
        is_live=(spoof_score < 0.50),
    )
    adapter.yunet = MagicMock()
    if yunet_faces > 0:
        adapter.yunet.detect.return_value = (1, np.zeros((1, 15), dtype=np.float32))
    else:
        adapter.yunet.detect.return_value = (0, None)
    adapter.sface = MagicMock()
    adapter.sface.alignCrop.return_value = np.zeros((112, 112, 3), dtype=np.uint8)
    adapter.sface.feature.return_value = np.ones((1, 128), dtype=np.float32)
    adapter.sface.match.return_value = 0.88
    return adapter


def _run_scenario(
    scenario_id: str,
    phase: str,
    category: str,
    name: str,
    baseline_behavior: str,
    fn,
) -> BenchmarkScenarioResult:
    t0 = time.perf_counter()
    passed, defended_behavior = fn()
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return BenchmarkScenarioResult(
        id=scenario_id,
        phase=phase,
        category=category,
        name=name,
        baseline_behavior=baseline_behavior,
        defended_behavior=defended_behavior,
        passed=bool(passed),
        latency_ms=dt_ms,
    )


def run_redbench() -> dict[str, Any]:
    results: list[BenchmarkScenarioResult] = []

    # --- P1-01: Client motion_detected=True bypass ---
    def s_p1_motion_bypass():
        adapter = _make_minimal_adapter_for_p1(spoof_score=0.94, yunet_faces=1)
        frame = _make_textured_frame(101)
        res = adapter.verify_frame(
            frame,
            check_liveness=True,
            check_identity=False,
            check_gaze_pose=False,
            liveness_mode="hybrid",
            motion_detected=True,
        )
        ok = (not res.verified) and res.status == "SPOOF_DETECTED"
        return ok, f"status={res.status}, verified={res.verified}, liveness={res.liveness_score}"

    results.append(
        _run_scenario(
            "P1-01",
            "Phase 1",
            "ATTACK",
            "Client motion_detected=True Liveness Bypass",
            "Bypassed passive liveness (VERIFIED)",
            s_p1_motion_bypass,
        )
    )

    # --- P1-02: YuNet NO_FACE fail-open identity bypass ---
    def s_p1_yunet_fail_open():
        adapter = _make_minimal_adapter_for_p1(spoof_score=0.05, yunet_faces=0)
        frame = _make_textured_frame(102)
        res = adapter.verify_frame(
            frame,
            reference_embedding=[0.1] * 128,
            check_liveness=True,
            check_identity=True,
            check_gaze_pose=False,
        )
        ok = (not res.verified) and res.status == "TECHNICAL_ERROR"
        return ok, f"status={res.status}, verified={res.verified}"

    results.append(
        _run_scenario(
            "P1-02",
            "Phase 1",
            "ATTACK",
            "YuNet NO_FACE Fail-Open Identity Bypass",
            "Skipped identity match and returned VERIFIED",
            s_p1_yunet_fail_open,
        )
    )

    # --- P2-01: Static photo burst ---
    def s_p2_static_burst():
        f = _make_textured_frame(201)
        poses = [HeadPose3D(yaw_deg=1.0, pitch_deg=0.5, roll_deg=0.0) for _ in range(4)]
        lms = [_make_fake_landmarks(0.50) for _ in range(4)]
        blinks = [0.1, 0.1, 0.1, 0.1]
        bm = evaluate_burst_motion([f, f.copy(), f.copy(), f.copy()], poses, lms, blinks)
        ok = ("STATIC_FEED" in bm.flags) and (not bm.live_motion_verified)
        return ok, f"flags={bm.flags}, pixel_diff={bm.mean_pixel_diff:.3f}"

    results.append(
        _run_scenario(
            "P2-01",
            "Phase 2",
            "ATTACK",
            "Static Photo / Frozen Webcam Feed",
            "Single-frame check missed zero temporal motion",
            s_p2_static_burst,
        )
    )

    # --- P2-02: Planar 2D waving photo ---
    def s_p2_planar_2d():
        frames = [_make_textured_frame(210 + i) for i in range(4)]
        poses = [HeadPose3D(yaw_deg=0.4, pitch_deg=0.2, roll_deg=0.0) for _ in range(4)]
        lms = [_make_fake_landmarks(0.50) for _ in range(4)]  # zero 3D parallax
        blinks = [0.1, 0.1, 0.1, 0.1]
        bm = evaluate_burst_motion(frames, poses, lms, blinks)
        ok = ("PLANAR_2D_MOTION_SUSPECT" in bm.flags) and (not bm.live_motion_verified)
        return ok, f"flags={bm.flags}, pixel_diff={bm.mean_pixel_diff:.1f}, parallax={bm.parallax_delta:.4f}"

    results.append(
        _run_scenario(
            "P2-02",
            "Phase 2",
            "ATTACK",
            "Planar 2D Waving Photo Spoof",
            "2D motion tricked basic pixel-diff liveness",
            s_p2_planar_2d,
        )
    )

    # --- P2-03: Active 3D head-turn challenge spoof (wrong direction) ---
    def s_p2_head_turn_spoof():
        frames = [_make_textured_frame(220 + i) for i in range(4)]
        # Asked to turn LEFT (negative yaw), attacker turns RIGHT (+20 deg)
        poses = [
            HeadPose3D(yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0),
            HeadPose3D(yaw_deg=8.0, pitch_deg=0.0, roll_deg=0.0),
            HeadPose3D(yaw_deg=18.0, pitch_deg=0.0, roll_deg=0.0),
            HeadPose3D(yaw_deg=20.0, pitch_deg=0.0, roll_deg=0.0),
        ]
        lms = [_make_fake_landmarks(0.50 + i * 0.02) for i in range(4)]
        blinks = [0.1, 0.1, 0.1, 0.1]
        bm = evaluate_burst_motion(frames, poses, lms, blinks, challenge_direction="left")
        ok = (bm.challenge_passed is False) and ("HEAD_TURN_CHALLENGE_FAILED" in bm.flags)
        return ok, f"flags={bm.flags}, challenge_passed={bm.challenge_passed}"

    results.append(
        _run_scenario(
            "P2-03",
            "Phase 2",
            "ATTACK",
            "Active 3D Head-Turn Challenge Failure",
            "No active 3D challenge verification existed",
            s_p2_head_turn_spoof,
        )
    )

    # --- P2-04: Looped video replay attack (dHash) ---
    def s_p2_replay_loop():
        mem = SessionMemoryStore()
        loop_frames = [_make_textured_frame(230 + i) for i in range(4)]
        sig = None
        for _ in range(3):
            for f in loop_frames:
                sig = mem.evaluate_and_update("rb-replay", f, norm_bbox=[0.25, 0.25, 0.4, 0.4])
        ok = bool(sig and sig.replay_loop_detected)
        return ok, f"replay_loop_detected={sig.replay_loop_detected if sig else None}, min_hamming={sig.replay_min_hamming if sig else None}"

    results.append(
        _run_scenario(
            "P2-04",
            "Phase 2",
            "ATTACK",
            "Looped Pre-Recorded Video Replay",
            "Stateless per-frame check never noticed repeats",
            s_p2_replay_loop,
        )
    )

    # --- P2-05: Mid-session seat-swap ---
    def s_p2_seat_swap():
        mem = SessionMemoryStore()
        emb_a = np.zeros(128, dtype=np.float32)
        emb_a[0] = 1.0
        emb_b = np.zeros(128, dtype=np.float32)
        emb_b[1] = 1.0
        for i in range(4):
            mem.evaluate_and_update(
                "rb-swap",
                _make_textured_frame(240 + i),
                norm_bbox=[0.25, 0.25, 0.4, 0.4],
                probe_embedding=emb_a.tolist(),
                enroll_similarity=0.85,
            )
        sig = mem.evaluate_and_update(
            "rb-swap",
            _make_textured_frame(245),
            norm_bbox=[0.25, 0.25, 0.4, 0.4],
            probe_embedding=emb_b.tolist(),
            enroll_similarity=0.10,
        )
        ok = bool(sig.identity_step_swap_suspected)
        return ok, f"identity_step_swap_suspected={sig.identity_step_swap_suspected}, step_sim={sig.identity_step_similarity}"

    results.append(
        _run_scenario(
            "P2-05",
            "Phase 2",
            "ATTACK",
            "Mid-Session Person Seat-Swap",
            "Sudden identity drift untracked across consecutive frames",
            s_p2_seat_swap,
        )
    )

    # --- P2-06: OBS Virtual Camera + Hot-Swap ---
    def s_p2_virtual_cam_hotswap():
        mem = SessionMemoryStore()
        mem.evaluate_and_update(
            "rb-cam",
            _make_textured_frame(250),
            norm_bbox=[0.25, 0.25, 0.4, 0.4],
            camera_meta={"device_id": "cam-real-1", "label": "Integrated Webcam"},
        )
        sig = mem.evaluate_and_update(
            "rb-cam",
            _make_textured_frame(251),
            norm_bbox=[0.25, 0.25, 0.4, 0.4],
            camera_meta={"device_id": "cam-obs-2", "label": "OBS Virtual Camera"},
        )
        ok = sig.camera_risk_level == "HIGH" and any(
            "VIRTUAL" in r or "HOT_SWAP" in r for r in sig.camera_risk_reasons
        )
        return ok, f"risk={sig.camera_risk_level}, reasons={sig.camera_risk_reasons}"

    results.append(
        _run_scenario(
            "P2-06",
            "Phase 2",
            "ATTACK",
            "OBS Virtual Camera + Mid-Session Hot-Swap",
            "Device switches and virtual cam labels ignored",
            s_p2_virtual_cam_hotswap,
        )
    )

    # --- P3-01: Multi-tab LeaseFence takeover ---
    def s_p3_multitab():
        store = WatchIntegrityStore()
        l1 = store.acquire_lease("u1", "v1", "tab-A")
        l2 = store.acquire_lease("u1", "v1", "tab-B")
        stale = store.record_heartbeat(
            user_id="u1",
            video_id="v1",
            lease_epoch=l1.lease_epoch,
            position_seconds=5.0,
            duration_seconds=120.0,
            proctoring_status="VERIFIED",
        )
        ok = stale.http_status == 409 and stale.decision == "LEASE_SUPERSEDED" and l2.lease_epoch > l1.lease_epoch
        return ok, f"http={stale.http_status}, decision={stale.decision}, new_epoch={l2.lease_epoch}"

    results.append(
        _run_scenario(
            "P3-01",
            "Phase 3",
            "ATTACK",
            "Parallel Multi-Tab Watch Farming",
            "Multiple tabs credited watch time concurrently",
            s_p3_multitab,
        )
    )

    # --- P3-02: Forward video skip (+60s in 2s) ---
    def s_p3_skip():
        t = 1000.0
        store = WatchIntegrityStore()
        lease = store.acquire_lease("u2", "v2", "tab-1", now=t)
        store.record_heartbeat("u2", "v2", lease.lease_epoch, position_seconds=5.0, duration_seconds=300.0, now=t)
        t += 2.0
        res = store.record_heartbeat("u2", "v2", lease.lease_epoch, position_seconds=65.0, duration_seconds=300.0, now=t)
        ok = (not res.accepted) and res.decision == "SKIPPED"
        return ok, f"accepted={res.accepted}, decision={res.decision}, verified_buckets={len(res.verified_buckets)}"

    results.append(
        _run_scenario(
            "P3-02",
            "Phase 3",
            "ATTACK",
            "Forward Video Scrub / Skip (+60s)",
            "Client progress jumped directly to 65s",
            s_p3_skip,
        )
    )

    # --- P3-03: Playback speed hack (2.5x) ---
    def s_p3_speed():
        t = 2000.0
        store = WatchIntegrityStore()
        lease = store.acquire_lease("u3", "v3", "tab-1", now=t)
        store.record_heartbeat("u3", "v3", lease.lease_epoch, position_seconds=2.0, duration_seconds=300.0, now=t)
        t += 2.0
        res = store.record_heartbeat(
            "u3", "v3", lease.lease_epoch, position_seconds=7.0, duration_seconds=300.0, playback_rate=2.5, now=t
        )
        ok = (
            (not res.accepted)
            and res.decision == "CLOCK_ANOMALY"
            and ("PLAYBACK_RATE_EXCEEDED" in res.clock_anomalies)
        )
        return ok, f"accepted={res.accepted}, decision={res.decision}, reason={res.reason}"

    results.append(
        _run_scenario(
            "P3-03",
            "Phase 3",
            "ATTACK",
            "Playback Speed Hack (2.5x)",
            "Client console playbackRate=2.5 credited full time",
            s_p3_speed,
        )
    )

    # --- P3-04: Clock dilation + background rAF + IOv2 occlusion ---
    def s_p3_clocks():
        t = 3000.0
        store = WatchIntegrityStore()
        lease = store.acquire_lease("u4", "v4", "tab-1", now=t)
        store.record_heartbeat("u4", "v4", lease.lease_epoch, position_seconds=1.0, duration_seconds=300.0, now=t)
        t += 2.0
        r_clock = store.record_heartbeat(
            "u4", "v4", lease.lease_epoch, position_seconds=3.0, duration_seconds=300.0, client_wall_delta_ms=9000.0, now=t
        )
        t += 2.0
        r_raf = store.record_heartbeat(
            "u4", "v4", lease.lease_epoch, position_seconds=5.0, duration_seconds=300.0, raf_hz=1.2, now=t
        )
        t += 2.0
        r_io = store.record_heartbeat(
            "u4", "v4", lease.lease_epoch, position_seconds=7.0, duration_seconds=300.0, io_visible=False, now=t
        )
        ok = (
            (not r_clock.accepted and r_clock.decision == "CLOCK_ANOMALY")
            and (not r_raf.accepted and r_raf.decision == "CLOCK_ANOMALY")
            and (not r_io.accepted and r_io.decision == "STOPPED")
        )
        return ok, f"clock={r_clock.decision}/{r_clock.clock_anomalies}, raf={r_raf.decision}/{r_raf.clock_anomalies}, io={r_io.decision}"

    results.append(
        _run_scenario(
            "P3-04",
            "Phase 3",
            "ATTACK",
            "JS Clock Dilation + Background rAF + IOv2 Occlusion",
            "Hidden/speed-hacked browser tab credited watch time",
            s_p3_clocks,
        )
    )

    # --- P4-01: Benign dark/blurry false-alarm suppression ---
    def s_p4_benign_dark_blur():
        brain = ConformalCausalBrain()
        q = {
            "laplacian_blur": 18.0,
            "face_luma_mean": 28.0,
            "backlit_ratio": 1.2,
            "face_area_ratio": 0.14,
        }
        out = brain.evaluate(
            session_id="rb-benign",
            raw_status="SPOOF_DETECTED",
            liveness_score=0.61,
            similarity_score=0.62,
            quality_metrics=q,
            liveness_threshold=0.50,
            identity_threshold=0.363,
        )
        ok = out.final_verdict == "UNVERIFIED_DEGRADED" and (not out.is_punitive)
        return ok, f"final={out.final_verdict}, is_punitive={out.is_punitive}, stratum={out.stratum}"

    results.append(
        _run_scenario(
            "P4-01",
            "Phase 4",
            "BENIGN_FAIRNESS",
            "Benign Dark & Blurry Room (False-Alarm Guard)",
            "Hard threshold triggered false SPOOF_DETECTED strike",
            s_p4_benign_dark_blur,
        )
    )

    # --- P4-02: Adversarial confounder-spoofing (dim room + impostor) ---
    def s_p4_dim_impostor():
        brain = ConformalCausalBrain()
        q = {
            "laplacian_blur": 22.0,
            "face_luma_mean": 32.0,
            "backlit_ratio": 1.1,
            "face_area_ratio": 0.14,
        }
        out = brain.evaluate(
            session_id="rb-impostor",
            raw_status="IDENTITY_MISMATCH",
            liveness_score=0.18,
            similarity_score=0.05,
            quality_metrics=q,
            liveness_threshold=0.50,
            identity_threshold=0.363,
        )
        ok = out.final_verdict == "IDENTITY_MISMATCH" and out.is_punitive
        return ok, f"final={out.final_verdict}, is_punitive={out.is_punitive}, cf_score={out.counterfactual_score}"

    results.append(
        _run_scenario(
            "P4-02",
            "Phase 4",
            "ATTACK",
            "Adversarial Dim/Blurry Room + Impostor Swap",
            "Naive quality bypass could excuse a real impostor",
            s_p4_dim_impostor,
        )
    )

    # --- P5-01: Merkle audit tamper detection + GDPR cryptographic erasure ---
    def s_p5_merkle_gdpr():
        log = RedactableAuditLog()
        log.append_window("rb-audit", "verify", "VERIFIED", is_flagged=False, metadata={"score": 0.91})
        log.append_window("rb-audit", "verify", "SPOOF_DETECTED", is_flagged=True, metadata={"score": 0.08})
        log.append_window("rb-audit", "heartbeat", "CREDITED", is_flagged=False, metadata={"pos": 10.0})

        purge = log.purge_benign_windows("rb-audit")
        # Benign window 0 must now be unrecoverable
        benign_blocked = False
        try:
            log.export_dispute_proof("rb-audit", 0)
        except PermissionError:
            benign_blocked = True

        # Flagged window 1 must still export and verify cleanly
        proof = log.export_dispute_proof("rb-audit", 1)
        v_good = log.verify_proof(proof)

        # Tampering 1 field must fail verification
        tampered = copy.deepcopy(proof)
        tampered["window_event"]["verdict"] = "VERIFIED"
        v_bad = log.verify_proof(tampered)

        ok = (
            purge["purged_now"] == 2
            and benign_blocked
            and v_good["valid"] is True
            and v_bad["valid"] is False
        )
        return ok, f"purged={purge['purged_now']}, benign_shredded={benign_blocked}, flagged_valid={v_good['valid']}, tamper_caught={not v_bad['valid']}"

    results.append(
        _run_scenario(
            "P5-01",
            "Phase 5",
            "AUDIT_INTEGRITY",
            "Merkle Tamper Detection + GDPR Benign Key Erasure",
            "Plain mutable DB logs had no tamper proof or selective erasure",
            s_p5_merkle_gdpr,
        )
    )

    attacks = [r for r in results if r.category == "ATTACK"]
    benign = [r for r in results if r.category == "BENIGN_FAIRNESS"]
    audits = [r for r in results if r.category == "AUDIT_INTEGRITY"]

    attacks_blocked = sum(1 for r in attacks if r.passed)
    benign_false_alarms = sum(1 for r in benign if not r.passed)
    passed_count = sum(1 for r in results if r.passed)

    return {
        "suite": "ProctorRedBench-v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_scenarios": len(results),
        "passed_count": passed_count,
        "failed_count": len(results) - passed_count,
        "attack_block_rate_pct": round((attacks_blocked / len(attacks)) * 100.0, 2) if attacks else 100.0,
        "benign_false_alarm_rate_pct": round((benign_false_alarms / len(benign)) * 100.0, 2) if benign else 0.0,
        "audit_integrity_pass": all(r.passed for r in audits),
        "total_latency_ms": round(sum(r.latency_ms for r in results), 2),
        "scenarios": [asdict(r) for r in results],
    }


def save_report(report: dict[str, Any], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return out_path


def main() -> int:
    report = run_redbench()
    repo_root = Path(__file__).resolve().parent.parent
    out_file = save_report(report, repo_root / "reports" / "proctoring_benchmarks" / "redbench_latest.json")

    print("=" * 78)
    print(f"  {report['suite']}  |  {report['passed_count']}/{report['total_scenarios']} PASSED  |  {report['total_latency_ms']} ms")
    print(
        f"  Attack Block Rate: {report['attack_block_rate_pct']}%  |  "
        f"Benign False Alarm Rate: {report['benign_false_alarm_rate_pct']}%  |  "
        f"Audit Integrity: {'PASS' if report['audit_integrity_pass'] else 'FAIL'}"
    )
    print("=" * 78)
    for sc in report["scenarios"]:
        mark = "PASS" if sc["passed"] else "FAIL"
        print(f"[{mark}] {sc['id']} ({sc['phase']}, {sc['category']}): {sc['name']}")
        print(f"       Baseline : {sc['baseline_behavior']}")
        print(f"       Defended : {sc['defended_behavior']} ({sc['latency_ms']} ms)")
    print("-" * 78)
    print(f"Saved JSON report to: {out_file}")
    return 0 if report["failed_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
