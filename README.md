# AI Proctoring & Video Face Verification Sandbox

Standalone, zero-dependency plug-and-play sandbox combining open-source face detection, head pose/gaze tracking, anti-spoofing liveness detection, and 1:1 face identity matching with an interactive HTML5 video player & live developer monitor.

## One-Click Run (Windows)
1. Clone this repository.
2. Double-click **`RUN.bat`**.
   - On the first run, it automatically creates `.venv/` and installs `ai_verification_service/requirements.txt`.
   - Starts the FastAPI verification server on `http://127.0.0.1:8095` and opens the interactive sandbox UI in your browser.

## macOS / Linux
```bash
chmod +x run.sh
./run.sh
```

## Included Open-Source Components
- **`proctoring_repos/Faceplugin-Open-Source-Liveness/`** (MIT-0) — `LivenessDetector` MobileNetV2 anti-spoofing (`weights/liveness.hdf5`).
- **`proctoring_repos/VijayDayakaran-AI-Proctoring-System/`** — MediaPipe `FaceDetector` (`blaze_face_short_range.tflite`), `FaceLandmarker` (`face_landmarker.task`), multi-face detection, head pose & eye-gaze tracking.
- **OpenCV Zoo YuNet + SFace** (`ai_verification_service/models/`) — 1:1 128-d face identity matching (`cv2.FaceDetectorYN` + `cv2.FaceRecognizerSF`).

## Run Automated Pipeline Tests
```bash
.venv\Scripts\python.exe -m ai_verification_service.test_pipeline
```
