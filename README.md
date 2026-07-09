# Hand & Finger Tracking

Real-time hand landmark detection and per-finger state classification using MediaPipe, running fully offline on your laptop camera.

## Project Overview

This project tracks 21 hand landmarks using a standard RGB webcam and computes the state (extended, curled, or partial) of each finger. It runs at ~30 FPS entirely on-device — no cloud calls, no internet required after setup.

Two delivery modes:
- **Browser frontend** — MediaPipe Hands via CDN, served locally
- **Python pipeline** — MediaPipe Tasks API, advanced smoothing and calibration

## Features

- 21 hand landmarks at ~30 FPS
- Per-finger state detection (extended / curled / partial)
- Real-time overlay (skeleton, landmarks, finger state rings)
- Headless mode for environments without display
- Frame capture and debug output
- Calibration wizard for custom thresholds
- Fully offline — no data leaves your machine

## Installation

`powershell
cd robotichand
python -m venv .venv
.venv\Scripts\Activate
pip install -r requirements.txt
`

### Requirements

- Python 3.10+
- Windows 10/11
- A webcam

## How to Run

### Browser Frontend

`powershell
python -m http.server 8080
`

Open http://localhost:8080 in Chrome/Edge. Click **List Cams**, select your camera, and press **Start**.

### Python Demo (Minimal)

`powershell
python demo_baseline.py --camera 0 --headless
`

Console shows detected hands, finger states, and FPS. Frames saved to debug_frames/.

### Python Demo (Advanced)

`powershell
python demo_advanced.py --camera 0 --headless
`

Adds temporal smoothing, hysteresis, and a calibration wizard.

## Technologies Used

| Component | Library | Purpose |
|-----------|---------|---------|
| Hand detection | mediapipe 0.10.x (Tasks API) | 21 3D landmarks |
| Camera capture | opencv-python 4.13+ | DirectShow camera |
| Model format | MediaPipe .task (TFLite) | On-device inference |
| Browser path | @mediapipe/hands (CDN) | WASM hand tracking |
| Finger state | Custom angle logic | Deterministic classification |
| ML alternative | PyTorch (optional) | MLP classifier |

## Project Structure

`
robotichand/
├── src/                 # Core Python modules
│   ├── inference.py     # HandTracker class
│   ├── finger_state.py  # Angle computation, thresholds
│   ├── preprocess.py    # Frame normalization
│   ├── hysteresis.py    # Temporal smoothing
│   └── telemetry.py     # FPS logging
├── demo_baseline.py     # Minimal real-time demo
├── demo_advanced.py     # Full pipeline + calibration
├── index.html           # Browser frontend
├── models/              # Model + calibration config
│   ├── hand_landmarker.task
│   └── calibration.json
├── tests/               # Unit and integration tests
├── deployment/          # Docker, packaging configs
├── training/            # ML model training (optional)
├── tools/               # Annotation utilities
└── requirements.txt     # Python dependencies
`

## Future Improvements

- Custom landmark model with synthetic data
- ONNX / TFLite int8 quantization for faster CPU inference
- Gesture recognition (swipe, pinch, grab, point)
- Multi-hand gesture vocabulary
- Real-time hand tracking via browser with lower latency
- Cross-platform Linux/macOS support

## Screenshots

(Screenshots coming soon)

## License

MIT
