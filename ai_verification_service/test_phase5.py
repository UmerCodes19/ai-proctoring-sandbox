"""
Unit & HTTP endpoint tests for Phase 5:
  - RedactableAudit-Log (RFC 9162 Merkle tree, HKDF Encrypt-then-MAC, GDPR erasure, STH verification)
  - ProctorRedBench (15 adversarial & fairness scenarios)
"""

from __future__ import annotations

import copy
import math
import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from ai_verification_service.audit_log import RedactableAuditLog
from ai_verification_service.redbench import run_redbench


class TestPhase5AuditLog(unittest.TestCase):
    def test_rfc9162_merkle_inclusion_proofs_all_tree_sizes(self):
        for n in (1, 2, 3, 4, 5, 7, 8, 9, 13, 16):
            log = RedactableAuditLog(signing_key=b"test-signing-key-32-bytes-000001")
            sid = f"sess-n-{n}"
            for i in range(n):
                log.append_window(
                    session_id=sid,
                    event_type="verify",
                    verdict="SPOOF_DETECTED" if i % 3 == 0 else "VERIFIED",
                    is_flagged=(i % 3 == 0),
                    metadata={"seq": i},
                )
            for idx in range(n):
                proof = log.export_dispute_proof(sid, idx)
                res = log.verify_proof(proof)
                self.assertTrue(res["valid"], f"Failed for n={n}, idx={idx}: {res}")
                self.assertTrue(res["sth_verified"])
                max_depth = 0 if n == 1 else int(math.ceil(math.log2(n)))
                self.assertLessEqual(len(proof["audit_path"]), max_depth)

    def test_tamper_detection_on_event_salt_path_and_sth(self):
        log = RedactableAuditLog(signing_key=b"test-signing-key-32-bytes-000002")
        for i in range(6):
            log.append_window("sess-tamper", "verify", "SPOOF_DETECTED" if i == 2 else "VERIFIED", i == 2, {"i": i})

        proof = log.export_dispute_proof("sess-tamper", 2)
        self.assertTrue(log.verify_proof(proof)["valid"])

        # 1. Tamper event verdict
        t1 = copy.deepcopy(proof)
        t1["window_event"]["verdict"] = "VERIFIED"
        self.assertFalse(log.verify_proof(t1)["valid"])

        # 2. Tamper salt
        t2 = copy.deepcopy(proof)
        t2["salt_hex"] = "00" * 16
        self.assertFalse(log.verify_proof(t2)["valid"])

        # 3. Tamper audit_path sibling
        t3 = copy.deepcopy(proof)
        t3["audit_path"][0]["hash"] = "ff" * 32
        self.assertFalse(log.verify_proof(t3)["valid"])

        # 4. Tamper STH signature
        t4 = copy.deepcopy(proof)
        t4["sth_signature"] = "aa" * 32
        self.assertFalse(log.verify_proof(t4)["valid"])

    def test_gdpr_cryptographic_erasure_keeps_flagged_proofs_valid(self):
        log = RedactableAuditLog(signing_key=b"test-signing-key-32-bytes-000003")
        log.append_window("sess-gdpr", "verify", "VERIFIED", is_flagged=False, metadata={"m": 0})
        log.append_window("sess-gdpr", "verify", "VERIFIED", is_flagged=False, metadata={"m": 1})
        log.append_window("sess-gdpr", "verify", "IDENTITY_MISMATCH", is_flagged=True, metadata={"m": 2})
        log.append_window("sess-gdpr", "watch_heartbeat", "RECORDED", is_flagged=False, metadata={"m": 3})
        log.append_window("sess-gdpr", "watch_heartbeat", "SKIPPED", is_flagged=True, metadata={"m": 4})

        before_root = log.get_tree_summary("sess-gdpr")["merkle_root"]
        purge = log.purge_benign_windows("sess-gdpr")
        after_root = log.get_tree_summary("sess-gdpr")["merkle_root"]

        self.assertEqual(purge["purged_now"], 3)
        self.assertEqual(purge["flagged_retained"], 2)
        self.assertEqual(before_root, after_root)

        # Benign windows cannot be decrypted
        for benign_idx in (0, 1, 3):
            with self.assertRaises(PermissionError):
                log.export_dispute_proof("sess-gdpr", benign_idx)

        # Flagged windows remain 100% exportable and verifiable against the exact same root
        for flagged_idx in (2, 4):
            proof = log.export_dispute_proof("sess-gdpr", flagged_idx)
            self.assertEqual(proof["merkle_root"], before_root)
            self.assertTrue(log.verify_proof(proof)["valid"])


class TestPhase5RedBenchAndHTTP(unittest.TestCase):
    def test_redbench_all_15_scenarios_pass(self):
        report = run_redbench()
        self.assertEqual(report["total_scenarios"], 15)
        self.assertEqual(report["failed_count"], 0, f"Failed scenarios: {[s for s in report['scenarios'] if not s['passed']]}")
        self.assertEqual(report["attack_block_rate_pct"], 100.0)
        self.assertEqual(report["benign_false_alarm_rate_pct"], 0.0)
        self.assertTrue(report["audit_integrity_pass"])

    def test_http_audit_and_redbench_endpoints(self):
        from ai_verification_service import app as app_mod

        with patch.dict(os.environ, {"AI_SERVICE_SHARED_SECRET": "", "AI_SANDBOX_ENABLED": "true"}):
            client = TestClient(app_mod.app)
            sid = "http-phase5-sess"
            app_mod._audit_log.reset_session(sid)
            app_mod._watch_store.reset("u-p5", "v-p5")

            # Acquire lease & send 1 benign heartbeat + 1 flagged skip heartbeat
            r_lease = client.post(
                "/api/v1/watch/lease/acquire",
                json={"user_id": "u-p5", "video_id": "v-p5", "client_tab_id": "t1"},
            )
            self.assertEqual(r_lease.status_code, 200)
            epoch = r_lease.json()["lease_epoch"]

            r_hb1 = client.post(
                "/api/v1/watch/heartbeat",
                json={
                    "user_id": "u-p5",
                    "video_id": "v-p5",
                    "lease_epoch": epoch,
                    "position_seconds": 2.0,
                    "duration_seconds": 200.0,
                    "session_id": sid,
                },
            )
            self.assertEqual(r_hb1.status_code, 200)

            r_hb2 = client.post(
                "/api/v1/watch/heartbeat",
                json={
                    "user_id": "u-p5",
                    "video_id": "v-p5",
                    "lease_epoch": epoch,
                    "position_seconds": 120.0,
                    "duration_seconds": 200.0,
                    "session_id": sid,
                },
            )
            self.assertEqual(r_hb2.status_code, 200)
            self.assertEqual(r_hb2.json()["decision"], "SKIPPED")

            # Tree summary should have 2 windows (1 benign, 1 flagged)
            r_tree = client.get(f"/api/v1/audit/tree?session_id={sid}")
            self.assertEqual(r_tree.status_code, 200)
            tree = r_tree.json()
            self.assertEqual(tree["tree_size"], 2)
            self.assertEqual(tree["flagged_count"], 1)

            # Purge benign keys
            r_purge = client.post("/api/v1/audit/purge-benign", json={"session_id": sid})
            self.assertEqual(r_purge.status_code, 200)
            self.assertEqual(r_purge.json()["purged_now"], 1)

            # Benign leaf 0 -> 410 Gone
            r_p0 = client.get(f"/api/v1/audit/proof?session_id={sid}&leaf_index=0")
            self.assertEqual(r_p0.status_code, 410)

            # Flagged leaf 1 -> 200 OK & verifies cleanly
            r_p1 = client.get(f"/api/v1/audit/proof?session_id={sid}&leaf_index=1")
            self.assertEqual(r_p1.status_code, 200)
            bundle = r_p1.json()

            r_ver = client.post("/api/v1/audit/verify-proof", json={"bundle": bundle})
            self.assertEqual(r_ver.status_code, 200)
            self.assertTrue(r_ver.json()["valid"])

            # Tamper -> valid=False
            tampered = copy.deepcopy(bundle)
            tampered["window_event"]["verdict"] = "RECORDED"
            r_bad = client.post("/api/v1/audit/verify-proof", json={"bundle": tampered})
            self.assertEqual(r_bad.status_code, 200)
            self.assertFalse(r_bad.json()["valid"])

            # RedBench endpoint -> 15/15 PASS
            r_rb = client.post("/api/v1/redbench/run")
            self.assertEqual(r_rb.status_code, 200)
            self.assertEqual(r_rb.json()["passed_count"], 15)
            self.assertEqual(r_rb.json()["failed_count"], 0)

        # Prod gating check: /api/v1/redbench/run must return 404 when sandbox disabled
        with patch.dict(
            os.environ,
            {"AI_SERVICE_ENV": "prod", "AI_SERVICE_SHARED_SECRET": "", "AI_SANDBOX_ENABLED": "false"},
        ):
            # Also allow prod auth check by passing matching secret
            pass
        with patch.dict(
            os.environ,
            {"AI_SERVICE_ENV": "dev", "AI_SERVICE_SHARED_SECRET": "", "AI_SANDBOX_ENABLED": "false"},
        ):
            client = TestClient(app_mod.app)
            r_gated = client.post("/api/v1/redbench/run")
            self.assertEqual(r_gated.status_code, 404)


if __name__ == "__main__":
    unittest.main()
