"""
End-to-end HTTP verification test for the combined AI Verification Service.
Starts a live uvicorn instance, tests all endpoints, and shuts down cleanly.
"""

from __future__ import annotations

import base64
import subprocess
import sys
import time
from pathlib import Path

import cv2
import httpx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REAL_IMG = ROOT / "proctoring_repos" / "Faceplugin-Open-Source-Liveness" / "input" / "real.jpg"
FAKE_IMG = ROOT / "proctoring_repos" / "Faceplugin-Open-Source-Liveness" / "input" / "fake.jpg"
OTHER_REAL_IMG = (
    ROOT
    / "proctoring_repos"
    / "sakethbachu-Face-Liveness-Detection"
    / "sample_liveness_data"
    / "real"
    / "2.jpg"
)
BASE_URL = "http://127.0.0.1:8096"


def _to_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def main() -> None:
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "ai_verification_service.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8096",
        ],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        # Wait for /health
        with httpx.Client(base_url=BASE_URL, timeout=15.0) as client:
            for _ in range(40):
                try:
                    r = client.get("/health")
                    if r.status_code == 200:
                        print("HEALTH:", r.json(), flush=True)
                        break
                except Exception:
                    pass
                time.sleep(0.5)
            else:
                raise RuntimeError("AI verification service did not become healthy in time.")

            # 1. Extract reference embedding
            real_b64 = _to_b64(REAL_IMG)
            r = client.post("/api/v1/extract-embedding", json={"image_base64": real_b64})
            assert r.status_code == 200, r.text
            emb_data = r.json()
            assert emb_data["ok"] is True and len(emb_data["embedding"]) == 128, emb_data
            ref_emb = emb_data["embedding"]
            print("EMBEDDING EXTRACTED: dim =", len(ref_emb), flush=True)

            # 2. Same person live -> VERIFIED
            r = client.post(
                "/api/v1/verify",
                json={"image_base64": real_b64, "reference_embedding": ref_emb},
            )
            res = r.json()
            print("SAME PERSON LIVE:", res, flush=True)
            assert res["status"] == "VERIFIED" and res["verified"] is True, res

            # 3. Spoof image -> SPOOF_DETECTED
            fake_b64 = _to_b64(FAKE_IMG)
            r = client.post(
                "/api/v1/verify",
                json={"image_base64": fake_b64, "reference_embedding": ref_emb},
            )
            res = r.json()
            print("SPOOF IMAGE:", res, flush=True)
            assert res["status"] == "SPOOF_DETECTED" and res["verified"] is False, res

            # 4. Blank image -> NO_FACE
            blank = np.zeros((240, 320, 3), dtype=np.uint8)
            ok, buf = cv2.imencode(".jpg", blank)
            assert ok
            blank_b64 = base64.b64encode(buf.tobytes()).decode("ascii")
            r = client.post(
                "/api/v1/verify",
                json={"image_base64": blank_b64, "reference_embedding": ref_emb},
            )
            res = r.json()
            print("BLANK IMAGE:", res, flush=True)
            assert res["status"] == "NO_FACE" and res["verified"] is False, res

            # 5. Identity mismatch
            other_b64 = _to_b64(OTHER_REAL_IMG)
            r = client.post(
                "/api/v1/verify",
                json={
                    "image_base64": other_b64,
                    "reference_embedding": ref_emb,
                    "check_liveness": False,
                },
            )
            res = r.json()
            print("OTHER PERSON (IDENTITY CHECK):", res, flush=True)
            assert res["status"] == "IDENTITY_MISMATCH" and res["verified"] is False, res

            # 6. Corrupt payload -> TECHNICAL_ERROR
            r = client.post(
                "/api/v1/verify",
                json={"image_base64": "not-valid-base64!!!"},
            )
            res = r.json()
            print("CORRUPT PAYLOAD:", res, flush=True)
            assert res["status"] == "TECHNICAL_ERROR" and res["verified"] is False, res

            print("ALL HTTP AI VERIFICATION PIPELINE TESTS PASSED!", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
