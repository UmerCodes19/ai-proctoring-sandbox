"""
Server-authoritative Anti-Cheat Video Watching & Playback Integrity Engine (Phase 3).

Implements:
  1. LeaseFence: Kleppmann-style monotonic server fencing tokens guaranteeing
     at most 1.0x global verified watch-time per learner across tabs, incognito
     windows, separate browsers, and multiple devices.
  2. Server-Side 10-Second Verified Watch Ledger: Wall-clock bounded watch-time
     accrual that rejects forward skips, speed hacks (>1.5x), and replays.
  3. Multi-Clock & Compositor Occlusion Auditing (MediaClock-Audit + IOv2):
     Detects JS Date.now()/performance.now() clock dilation, background/OS-window
     rAF compositor throttling, and IntersectionObserver v2 occlusion.
  4. Exact Timestamp Resume State: Persists last verified playhead position.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ActiveLease:
    user_id: str
    video_id: str
    client_tab_id: str
    lease_epoch: int
    acquired_at: float
    expires_at: float


@dataclass
class WatchProgressState:
    user_id: str
    video_id: str
    duration_seconds: float = 0.0
    last_position_seconds: float = 0.0
    max_position_seconds: float = 0.0
    verified_seconds: float = 0.0
    verified_buckets: set[int] = field(default_factory=set)
    last_heartbeat_server_ts: Optional[float] = None
    heartbeat_count: int = 0
    clock_anomaly_count: int = 0
    skip_rejection_count: int = 0
    is_completed: bool = False
    recent_audit: deque[dict] = field(default_factory=lambda: deque(maxlen=50))


@dataclass
class HeartbeatOutcome:
    http_status: int
    accepted: bool
    decision: str          # RECORDED | STOPPED | SKIPPED | LEASE_SUPERSEDED | CLOCK_ANOMALY
    reason: str
    lease_epoch: int
    active_lease_epoch: int
    verified_seconds: float
    verified_buckets: list[int]
    percentage: int
    is_completed: bool
    last_position_seconds: float
    clock_anomalies: list[str]
    clock_anomaly_count: int
    wall_delta_sec: float
    media_delta_sec: float


class WatchIntegrityStore:
    """
    Thread-safe in-memory store for LeaseFence and Server Verified Watch Ledger.
    Designed with clean atomic boundaries so it maps 1:1 to Redis + PostgreSQL on integration.
    """

    def __init__(
        self,
        lease_ttl_seconds: int = 60,
        bucket_size_seconds: int = 10,
        max_playback_rate: float = 1.5,
        completion_ratio: float = 0.85,
    ) -> None:
        self.lease_ttl_seconds = lease_ttl_seconds
        self.bucket_size_seconds = bucket_size_seconds
        self.max_playback_rate = max_playback_rate
        self.completion_ratio = completion_ratio
        self._lock = threading.Lock()
        self._user_epochs: dict[str, int] = {}
        self._active_leases: dict[str, ActiveLease] = {}
        self._progress: dict[tuple[str, str], WatchProgressState] = {}

    def acquire_lease(
        self,
        user_id: str,
        video_id: str,
        client_tab_id: str,
        now: Optional[float] = None,
    ) -> ActiveLease:
        """Atomically increment per-user monotonic lease_epoch, fencing out all older tabs/devices."""
        ts = time.time() if now is None else now
        with self._lock:
            next_epoch = self._user_epochs.get(user_id, 0) + 1
            self._user_epochs[user_id] = next_epoch
            lease = ActiveLease(
                user_id=user_id,
                video_id=video_id,
                client_tab_id=client_tab_id,
                lease_epoch=next_epoch,
                acquired_at=ts,
                expires_at=ts + self.lease_ttl_seconds,
            )
            self._active_leases[user_id] = lease
            return lease

    def get_state(self, user_id: str, video_id: str) -> dict:
        with self._lock:
            st = self._progress.get((user_id, video_id))
            active_epoch = self._user_epochs.get(user_id, 0)
            if st is None:
                return {
                    "user_id": user_id,
                    "video_id": video_id,
                    "duration_seconds": 0.0,
                    "last_position_seconds": 0.0,
                    "max_position_seconds": 0.0,
                    "verified_seconds": 0.0,
                    "verified_buckets": [],
                    "percentage": 0,
                    "is_completed": False,
                    "clock_anomaly_count": 0,
                    "skip_rejection_count": 0,
                    "active_lease_epoch": active_epoch,
                    "recent_audit": [],
                }
            pct = (
                min(100, int(round((st.verified_seconds / st.duration_seconds) * 100)))
                if st.duration_seconds > 0
                else 0
            )
            return {
                "user_id": user_id,
                "video_id": video_id,
                "duration_seconds": round(st.duration_seconds, 2),
                "last_position_seconds": round(st.last_position_seconds, 2),
                "max_position_seconds": round(st.max_position_seconds, 2),
                "verified_seconds": round(st.verified_seconds, 2),
                "verified_buckets": sorted(st.verified_buckets),
                "percentage": pct,
                "is_completed": st.is_completed,
                "clock_anomaly_count": st.clock_anomaly_count,
                "skip_rejection_count": st.skip_rejection_count,
                "active_lease_epoch": active_epoch,
                "recent_audit": list(st.recent_audit),
            }

    def reset(self, user_id: str, video_id: str) -> None:
        with self._lock:
            self._progress.pop((user_id, video_id), None)

    def record_heartbeat(
        self,
        user_id: str,
        video_id: str,
        lease_epoch: int,
        position_seconds: float,
        duration_seconds: float,
        playback_rate: float = 1.0,
        client_wall_delta_ms: Optional[float] = None,
        raf_hz: Optional[float] = None,
        tab_visible: bool = True,
        window_focused: bool = True,
        io_visible: Optional[bool] = None,
        proctoring_status: str = "VERIFIED",
        now: Optional[float] = None,
    ) -> HeartbeatOutcome:
        """
        Validate a watch heartbeat against LeaseFence, wall-clock plausibility,
        multi-clock coherence, compositor visibility, and proctoring state.
        """
        ts = time.time() if now is None else now
        position_seconds = max(0.0, float(position_seconds))
        duration_seconds = max(0.0, float(duration_seconds))

        with self._lock:
            active_epoch = self._user_epochs.get(user_id, 0)
            active_lease = self._active_leases.get(user_id)
            st = self._progress.get((user_id, video_id))
            if st is None:
                st = WatchProgressState(
                    user_id=user_id,
                    video_id=video_id,
                    duration_seconds=duration_seconds,
                )
                self._progress[(user_id, video_id)] = st
            elif duration_seconds > 0:
                st.duration_seconds = duration_seconds

            def _pct() -> int:
                if st.duration_seconds <= 0:
                    return 0
                return min(100, int(round((st.verified_seconds / st.duration_seconds) * 100)))

            def _make_outcome(
                http_status: int,
                accepted: bool,
                decision: str,
                reason: str,
                anomalies: list[str],
                wall_d: float,
                media_d: float,
            ) -> HeartbeatOutcome:
                st.recent_audit.appendleft(
                    {
                        "server_ts": round(ts, 2),
                        "from_sec": round(max(0.0, position_seconds - max(0.0, media_d)), 2),
                        "to_sec": round(position_seconds, 2),
                        "rate": round(playback_rate, 2),
                        "decision": decision,
                        "reason": reason,
                        "anomalies": anomalies,
                    }
                )
                return HeartbeatOutcome(
                    http_status=http_status,
                    accepted=accepted,
                    decision=decision,
                    reason=reason,
                    lease_epoch=lease_epoch,
                    active_lease_epoch=active_epoch,
                    verified_seconds=round(st.verified_seconds, 2),
                    verified_buckets=sorted(st.verified_buckets),
                    percentage=_pct(),
                    is_completed=st.is_completed,
                    last_position_seconds=round(st.last_position_seconds, 2),
                    clock_anomalies=anomalies,
                    clock_anomaly_count=st.clock_anomaly_count,
                    wall_delta_sec=round(wall_d, 3),
                    media_delta_sec=round(media_d, 3),
                )

            # 1. Monotonic LeaseFence check (strictly rejects stale tabs/incognito/devices)
            if active_epoch == 0 or lease_epoch < active_epoch or active_lease is None:
                return _make_outcome(
                    409,
                    False,
                    "LEASE_SUPERSEDED",
                    f"Stale lease epoch {lease_epoch} < active epoch {active_epoch} (another tab/device took over).",
                    ["LEASE_SUPERSEDED"],
                    0.0,
                    0.0,
                )
            if active_lease.video_id != video_id:
                return _make_outcome(
                    409,
                    False,
                    "LEASE_SUPERSEDED",
                    f"Active lease belongs to another video ({active_lease.video_id}).",
                    ["LEASE_WRONG_VIDEO"],
                    0.0,
                    0.0,
                )
            # Renew active lease TTL on valid epoch contact
            active_lease.expires_at = ts + self.lease_ttl_seconds

            # Compute wall-clock and media deltas
            prev_ts = st.last_heartbeat_server_ts
            prev_pos = st.last_position_seconds
            wall_delta = max(0.0, ts - prev_ts) if prev_ts is not None else 0.0
            media_delta = position_seconds - prev_pos if prev_ts is not None else 0.0

            # 2. Visibility, Focus & Proctoring Eligibility Checks
            if not tab_visible:
                st.last_heartbeat_server_ts = ts
                return _make_outcome(
                    200, False, "STOPPED", "Browser tab hidden — progress paused.", ["TAB_HIDDEN"], wall_delta, media_delta
                )
            if not window_focused:
                st.last_heartbeat_server_ts = ts
                return _make_outcome(
                    200, False, "STOPPED", "Browser window unfocused — progress paused.", ["WINDOW_BLURRED"], wall_delta, media_delta
                )
            if io_visible is False:
                st.last_heartbeat_server_ts = ts
                return _make_outcome(
                    200, False, "STOPPED", "Video element occluded (IntersectionObserver v2) — progress paused.", ["VIDEO_OCCLUDED"], wall_delta, media_delta
                )
            if proctoring_status not in ("VERIFIED", "BYPASSED_OFF"):
                st.last_heartbeat_server_ts = ts
                return _make_outcome(
                    200,
                    False,
                    "STOPPED",
                    f"Proctoring status is {proctoring_status} — progress suspended.",
                    [f"PROCTORING_{proctoring_status}"],
                    wall_delta,
                    media_delta,
                )

            # 3. Multi-Clock & Compositor Auditing (MediaClock-Audit)
            anomalies: list[str] = []
            if playback_rate > self.max_playback_rate + 0.01:
                anomalies.append("PLAYBACK_RATE_EXCEEDED")

            if raf_hz is not None and raf_hz < 5.0:
                anomalies.append("COMPOSITOR_THROTTLED_BACKGROUND")

            if (
                client_wall_delta_ms is not None
                and prev_ts is not None
                and wall_delta >= 2.0
            ):
                client_wall_sec = max(0.0, float(client_wall_delta_ms) / 1000.0)
                ratio = client_wall_sec / max(wall_delta, 0.5)
                if ratio > 1.35 or (ratio < 0.45 and wall_delta <= 12.0):
                    anomalies.append("JS_CLOCK_DILATION_SUSPECT")

            if anomalies:
                st.clock_anomaly_count += 1
                st.last_heartbeat_server_ts = ts
                st.last_position_seconds = position_seconds
                return _make_outcome(
                    200,
                    False,
                    "CLOCK_ANOMALY",
                    f"Clock/render invariant violated: {', '.join(anomalies)}.",
                    anomalies,
                    wall_delta,
                    media_delta,
                )

            # 4. Wall-Clock Plausibility & Anti-Skip Clamping
            if prev_ts is None:
                # First heartbeat establishes anchor; allow at most 5.0s initial credit
                initial_credit = min(position_seconds, 5.0)
                st.verified_seconds += initial_credit
                if initial_credit > 0.5:
                    st.verified_buckets.add(int(position_seconds // self.bucket_size_seconds))
                st.last_position_seconds = position_seconds
                st.max_position_seconds = max(st.max_position_seconds, position_seconds)
                st.last_heartbeat_server_ts = ts
                st.heartbeat_count += 1
                return _make_outcome(
                    200,
                    True,
                    "RECORDED",
                    f"Initial heartbeat anchored (+{initial_credit:.1f}s credited).",
                    [],
                    0.0,
                    initial_credit,
                )

            max_allowed = wall_delta * self.max_playback_rate + 2.5
            if media_delta > max_allowed:
                st.skip_rejection_count += 1
                st.last_heartbeat_server_ts = ts
                st.last_position_seconds = position_seconds
                return _make_outcome(
                    200,
                    False,
                    "SKIPPED",
                    f"Forward jump +{media_delta:.1f}s in {wall_delta:.1f}s wall-time exceeds {max_allowed:.1f}s bound — gap NOT credited.",
                    ["FORWARD_SKIP_REJECTED"],
                    wall_delta,
                    media_delta,
                )

            if media_delta <= 0.0:
                # Rewind or paused playhead: preserve monotonic verified_seconds, update anchor
                st.last_heartbeat_server_ts = ts
                st.last_position_seconds = position_seconds
                return _make_outcome(
                    200,
                    True,
                    "RECORDED",
                    "Rewind or stationary playhead — verified total preserved.",
                    [],
                    wall_delta,
                    media_delta,
                )

            # Genuine plausible forward watch!
            credited = min(media_delta, wall_delta * self.max_playback_rate + 1.0)
            st.verified_seconds = (
                min(st.duration_seconds, st.verified_seconds + credited)
                if st.duration_seconds > 0
                else st.verified_seconds + credited
            )
            start_bucket = int(prev_pos // self.bucket_size_seconds)
            end_bucket = int(position_seconds // self.bucket_size_seconds)
            if st.duration_seconds > 0 and position_seconds >= st.duration_seconds - 1.5:
                final_bucket = int(max(0.0, st.duration_seconds - 0.01) // self.bucket_size_seconds)
                end_bucket = max(end_bucket, final_bucket)
            for b in range(start_bucket, end_bucket + 1):
                st.verified_buckets.add(b)

            st.last_position_seconds = position_seconds
            st.max_position_seconds = max(st.max_position_seconds, position_seconds)
            st.last_heartbeat_server_ts = ts
            st.heartbeat_count += 1

            if (
                st.duration_seconds > 0
                and st.verified_seconds >= st.duration_seconds * self.completion_ratio
                and st.max_position_seconds >= st.duration_seconds * self.completion_ratio
            ):
                st.is_completed = True

            return _make_outcome(
                200,
                True,
                "RECORDED",
                f"Server verified +{credited:.1f}s (wall {wall_delta:.1f}s, epoch #{lease_epoch}).",
                [],
                wall_delta,
                media_delta,
            )
