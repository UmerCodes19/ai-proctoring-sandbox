"""
Unit & HTTP endpoint tests for Phase 3 Anti-Cheat Video Watching (LeaseFence,
Server 10s Verified Watch Ledger, Multi-Clock & Compositor Auditing, Timestamp Resume).
"""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from ai_verification_service.watch_integrity import WatchIntegrityStore


class TestPhase3WatchIntegrity(unittest.TestCase):
    def test_monotonic_lease_fence_rejects_stale_tab_with_409(self):
        store = WatchIntegrityStore()
        l1 = store.acquire_lease("u1", "vid1", "tab-A", now=1000.0)
        l2 = store.acquire_lease("u1", "vid1", "tab-B", now=1005.0)
        self.assertEqual(l1.lease_epoch, 1)
        self.assertEqual(l2.lease_epoch, 2)

        # Tab A sends zombie heartbeat with stale epoch 1 -> 409 LEASE_SUPERSEDED
        out_stale = store.record_heartbeat(
            user_id="u1",
            video_id="vid1",
            lease_epoch=1,
            position_seconds=10.0,
            duration_seconds=100.0,
            now=1010.0,
        )
        self.assertEqual(out_stale.http_status, 409)
        self.assertEqual(out_stale.decision, "LEASE_SUPERSEDED")
        self.assertFalse(out_stale.accepted)

        # Tab B with current epoch 2 succeeds
        out_ok = store.record_heartbeat(
            user_id="u1",
            video_id="vid1",
            lease_epoch=2,
            position_seconds=5.0,
            duration_seconds=100.0,
            now=1010.0,
        )
        self.assertEqual(out_ok.http_status, 200)
        self.assertTrue(out_ok.accepted)
        self.assertEqual(out_ok.decision, "RECORDED")

    def test_forward_skip_rejected_and_buckets_not_credited(self):
        store = WatchIntegrityStore()
        lease = store.acquire_lease("u2", "vid1", "tab-1", now=1000.0)

        # Anchor at 5s
        store.record_heartbeat(
            user_id="u2", video_id="vid1", lease_epoch=lease.lease_epoch,
            position_seconds=5.0, duration_seconds=120.0, now=1005.0,
        )
        # Normal watch +5s in 5s wall-time -> accepted (bucket 0 & 1)
        ok = store.record_heartbeat(
            user_id="u2", video_id="vid1", lease_epoch=lease.lease_epoch,
            position_seconds=10.0, duration_seconds=120.0, now=1010.0,
        )
        self.assertTrue(ok.accepted)
        self.assertAlmostEqual(ok.verified_seconds, 10.0, places=1)

        # Attacker scrubs forward +60s in 2s wall-time -> SKIPPED, buckets 2..6 NOT credited
        skip = store.record_heartbeat(
            user_id="u2", video_id="vid1", lease_epoch=lease.lease_epoch,
            position_seconds=70.0, duration_seconds=120.0, now=1012.0,
        )
        self.assertFalse(skip.accepted)
        self.assertEqual(skip.decision, "SKIPPED")
        self.assertAlmostEqual(skip.verified_seconds, 10.0, places=1)
        self.assertNotIn(4, skip.verified_buckets)

    def test_multi_clock_speed_dilation_and_compositor_throttle_caught(self):
        store = WatchIntegrityStore()
        lease = store.acquire_lease("u3", "vid1", "tab-1", now=2000.0)
        store.record_heartbeat(
            user_id="u3", video_id="vid1", lease_epoch=lease.lease_epoch,
            position_seconds=4.0, duration_seconds=120.0, now=2004.0,
        )

        # 1. Playback rate > 1.5x
        r_speed = store.record_heartbeat(
            user_id="u3", video_id="vid1", lease_epoch=lease.lease_epoch,
            position_seconds=12.0, duration_seconds=120.0, playback_rate=2.5, now=2009.0,
        )
        self.assertEqual(r_speed.decision, "CLOCK_ANOMALY")
        self.assertIn("PLAYBACK_RATE_EXCEEDED", r_speed.clock_anomalies)

        # 2. JS clock dilation (client claims 30s elapsed in 5s real server wall-time)
        r_dil = store.record_heartbeat(
            user_id="u3", video_id="vid1", lease_epoch=lease.lease_epoch,
            position_seconds=17.0, duration_seconds=120.0,
            client_wall_delta_ms=30000.0, now=2014.0,
        )
        self.assertEqual(r_dil.decision, "CLOCK_ANOMALY")
        self.assertIn("JS_CLOCK_DILATION_SUSPECT", r_dil.clock_anomalies)

        # 3. Background compositor rAF throttling (<5 Hz)
        r_raf = store.record_heartbeat(
            user_id="u3", video_id="vid1", lease_epoch=lease.lease_epoch,
            position_seconds=22.0, duration_seconds=120.0,
            raf_hz=1.0, now=2019.0,
        )
        self.assertEqual(r_raf.decision, "CLOCK_ANOMALY")
        self.assertIn("COMPOSITOR_THROTTLED_BACKGROUND", r_raf.clock_anomalies)

        # 4. IOv2 Occluded video
        r_occ = store.record_heartbeat(
            user_id="u3", video_id="vid1", lease_epoch=lease.lease_epoch,
            position_seconds=27.0, duration_seconds=120.0,
            io_visible=False, now=2024.0,
        )
        self.assertEqual(r_occ.decision, "STOPPED")
        self.assertIn("VIDEO_OCCLUDED", r_occ.clock_anomalies)

    def test_phase3_fastapi_watch_endpoints(self):
        from ai_verification_service import app as app_mod

        fake_pipeline = MagicMock()
        with patch.object(app_mod, "get_pipeline", return_value=fake_pipeline):
            client = TestClient(app_mod.app)

            r_lease = client.post(
                "/api/v1/watch/lease/acquire",
                json={"user_id": "http-u1", "video_id": "v-99", "client_tab_id": "tab-1"},
            )
            self.assertEqual(r_lease.status_code, 200)
            epoch1 = r_lease.json()["lease_epoch"]

            r_hb = client.post(
                "/api/v1/watch/heartbeat",
                json={
                    "user_id": "http-u1",
                    "video_id": "v-99",
                    "lease_epoch": epoch1,
                    "position_seconds": 5.0,
                    "duration_seconds": 100.0,
                    "playback_rate": 1.0,
                    "raf_hz": 60.0,
                    "proctoring_status": "VERIFIED",
                },
            )
            self.assertEqual(r_hb.status_code, 200)
            self.assertTrue(r_hb.json()["accepted"])

            # Acquire a newer lease from tab-2 -> tab-1 gets HTTP 409!
            r_lease2 = client.post(
                "/api/v1/watch/lease/acquire",
                json={"user_id": "http-u1", "video_id": "v-99", "client_tab_id": "tab-2"},
            )
            self.assertGreater(r_lease2.json()["lease_epoch"], epoch1)

            r_409 = client.post(
                "/api/v1/watch/heartbeat",
                json={
                    "user_id": "http-u1",
                    "video_id": "v-99",
                    "lease_epoch": epoch1,
                    "position_seconds": 10.0,
                    "duration_seconds": 100.0,
                },
            )
            self.assertEqual(r_409.status_code, 409)
            self.assertEqual(r_409.json()["decision"], "LEASE_SUPERSEDED")

            # Verify state endpoint returns exact resume position
            r_st = client.get("/api/v1/watch/state", params={"user_id": "http-u1", "video_id": "v-99"})
            self.assertEqual(r_st.status_code, 200)
            self.assertEqual(r_st.json()["last_position_seconds"], 5.0)

            # Reset cleans state
            r_rst = client.post("/api/v1/watch/reset", json={"user_id": "http-u1", "video_id": "v-99"})
            self.assertEqual(r_rst.status_code, 200)


if __name__ == "__main__":
    unittest.main()
