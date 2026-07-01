# IR Hand Tracker Prototype

This repository is a starter path for hand and finger tracking from a laptop IR/Windows Hello/FaceID-style camera, with a web UI that shows the feed, overlays, FPS, confidence, and per-finger coordinates/state.

## Real-Time Python MediaPipe Hand Tracker

The root-level Python app is the direct implementation for the default laptop webcam. It uses OpenCV for camera input and display, MediaPipe Hands for one-hand tracking, and a reusable JSON packet for future ESP32 export.

Install and run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py --camera 0 --width 640 --height 480 --fps 30
```

If Windows only exposes the Python launcher, use `py -m venv .venv` for the first command.

On Windows, if the default backend cannot open the webcam, try:

```powershell
python main.py --camera 0 --backend dshow
python main.py --camera 0 --backend msmf
```

The live window displays the camera feed, all 21 MediaPipe landmarks, skeletal hand connections, FPS, finger states, and the detected gesture. Press `q` or `Esc` to exit.

Debug landmark output is printed as compact JSON every 30 frames by default. Change the interval with `--print-every 10`, or disable console output with `--print-every 0`.

For a quick GUI smoke test that opens the camera window and exits automatically:

```powershell
python main.py --max-frames 120 --print-every 0
```

Recognized gestures:

- Open Hand
- Closed Fist
- Pointing
- Thumbs Up
- Peace Sign

Python module layout:

```text
camera.py           OpenCV webcam setup and frame capture
hand_tracker.py     MediaPipe Hands detection, 21-landmark extraction, drawing
gesture_detector.py Finger extension and gesture recognition logic
main.py             Real-time application loop, FPS, console/debug export
requirements.txt    Python dependencies for the MediaPipe desktop app
```

## Assumptions

The hardware answers were not provided, so this prototype assumes:

- OS: Windows, because the workspace is on Windows.
- Processing: local-only.
- First target: browser UI plus a native camera fallback.
- Preferred implementation: JavaScript UI, MediaPipe in browser when available, Python/OpenCV for native IR capture.
- Target: 15-30 FPS at 640x480 or 960x540.

The important hardware caveat: built-in IR cameras used for Windows Hello or FaceID-class authentication are often locked down, exposed only to OS biometric services, or unavailable to browsers. A native capture path is therefore the recommended default.

## Architecture Options

| Option | Path | Pros | Cons | Best use |
| --- | --- | --- | --- | --- |
| Pure web | `getUserMedia` -> canvas -> MediaPipe Tasks Vision | Fast to try, no native install, easy UI | Browser may only expose RGB camera; IR stream often blocked; CDN/model download needed | USB/UVC cameras and normal webcams |
| Native + web stream | OpenCV/OS camera API -> MJPEG/JSON -> web canvas | Most realistic for IR hardware; easy diagnostics; local-only | Requires Python deps and sometimes drivers/admin setup | Recommended for laptop IR/Windows Hello camera experiments |
| Electron | Electron shell -> same web UI, optional native helper | Packaged desktop app; tighter local UX | Still needs native capture helper for locked IR streams | Later productization |

## Recommended Approach

Use **native capture + web UI** first, then fall back to pure browser if the IR device appears in `getUserMedia`.

Text architecture diagram:

```text
IR camera / webcam
  -> Native capture (OpenCV: DirectShow, MSMF, AVFoundation, V4L2)
  -> IR preprocessing (gray, normalize, CLAHE, blur, resize)
  -> Classical CV fallback (threshold, contour, hull, convexity defects)
  -> Flask endpoints
       /video.mjpg  -> web canvas frame
       /api/state   -> outline + fingertip JSON
  -> Browser UI
       canvas overlay, finger table, FPS, controls, calibration

Browser-accessible camera
  -> getUserMedia
  -> canvas preprocessing filters
  -> MediaPipe HandLandmarker
  -> finger-state math
  -> canvas overlay + table
```

Message flow:

1. Browser mode: `getUserMedia()` opens a video source, each animation frame is drawn to canvas, MediaPipe detects 21 landmarks, the UI computes finger state and draws overlays.
2. Native mode: Python reads frames from OpenCV, preprocesses and detects contour/fingertips, streams MJPEG to the UI, and publishes JSON at `/api/state`.
3. Calibration stores open/closed curl values in `localStorage`, then normalizes live curl scores per finger.

## Software Stack

Pinned starter versions:

- Browser model: `@mediapipe/tasks-vision@0.10.20`
- Browser model asset: `hand_landmarker.task`, float16 model variant
- Python: 3.10+
- Desktop hand tracker: `opencv-python`, `mediapipe`
- Native capture/server: `opencv-python==4.10.0.84`, `flask==3.0.3`, `numpy==2.0.2`
- Electron example: `electron@^31.3.1`

Cross-platform option: Python + OpenCV + Flask MJPEG.

Platform-native high-performance options:

- Windows: C++ Media Foundation or DirectShow capture, then WebRTC/libdatachannel or a local WebSocket.
- macOS: AVFoundation capture helper in Swift/Objective-C, then local WebRTC/MJPEG.
- Linux: V4L2 or GStreamer capture, optionally with udev rules and `v4l2-ctl` diagnostics.

## Run The Browser Prototype

```powershell
python -m http.server 5173 --directory web
```

Open `http://127.0.0.1:5173`.

Use `Browser Camera` first. If your IR device is exposed as a normal camera, choose it from the camera dropdown. If only the RGB camera appears, use the native path below.

## Run The Native IR Fallback

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r native\requirements.txt
python native\ir_mjpeg_server.py --camera 0 --backend dshow --width 640 --height 480 --draw-debug
```

Open `http://127.0.0.1:8765`.

Try camera indices if needed:

```powershell
python native\ir_mjpeg_server.py --camera 1 --backend dshow
python native\ir_mjpeg_server.py --camera 0 --backend msmf
```

Manual setup is sometimes required. On Windows, the IR camera may not be exposed at all outside Windows Hello. Device Manager, OEM camera drivers, and camera privacy settings can affect visibility. On Linux, the user may need to be in the `video` group or add udev rules. On macOS/iOS-style TrueDepth/FaceID hardware, raw IR/depth access is usually restricted by platform APIs.

## Capture Strategy For IR Cameras

Browser:

- `navigator.mediaDevices.enumerateDevices()` lists browser-visible cameras.
- `getUserMedia()` can only access devices the OS and browser expose.
- Browser access requires `localhost`, HTTPS, or another secure context.
- IR/biometric streams are often hidden or presented as a normal RGB stream.

Windows:

- Try OpenCV backends `dshow` and `msmf`.
- Check Windows privacy settings and Device Manager.
- Windows Hello IR devices may be exclusive to the biometric stack.
- For production, prefer a dedicated UVC IR camera, Intel RealSense, Luxonis OAK, Ultraleap, or Azure Kinect-style hardware.

macOS:

- AVFoundation usually exposes standard cameras.
- FaceID/TrueDepth raw streams are generally locked down on Apple devices.
- For a native app, use AVFoundation and request camera permission.

Linux:

- Inspect devices with `v4l2-ctl --list-devices` and `v4l2-ctl --list-formats-ext -d /dev/videoX`.
- Try OpenCV backend `v4l2`.
- Some IR cameras expose grayscale formats such as `Y8`, `GREY`, or `YUYV`.

## IR Preprocessing Pipeline

The native server implements this baseline:

1. Convert frame to grayscale.
2. Rotate/flip if requested.
3. Resize to a fixed processing resolution.
4. Normalize intensities to `0..255`.
5. Apply CLAHE for local contrast.
6. Gaussian blur to reduce sensor noise.
7. Segment with Otsu thresholding, invert if the foreground polarity is wrong.
8. Morphological open/close for cleaner contours.

Adapting RGB-trained models to IR:

- Replicate grayscale IR into 3 channels before model input.
- Normalize contrast aggressively and avoid saturation.
- Use MediaPipe as a first pass, but expect weaker performance on IR.
- Collect IR examples and fine-tune a lightweight landmark model if MediaPipe confidence is unstable.
- During training, augment with grayscale conversion, contrast shifts, blur, sensor noise, brightness/gain changes, hand scale, rotation, and partial occlusion.

## Landmark And Outline Methods

MediaPipe / TensorFlow.js:

- Use MediaPipe HandLandmarker for 21 landmarks and optional world `z`.
- Works best when the IR frame resembles visible-light hand images after normalization.
- In this repo, browser mode runs MediaPipe on the canvas frame.

Custom lightweight model:

- Collect 500-2,000 IR frames across users, distances, open/closed poses, rotations, and lighting.
- Label 21 landmarks with CVAT, Label Studio, or a custom click tool.
- Fine-tune a MobileNetV3/EfficientNet-lite heatmap or coordinate-regression model.
- Export to ONNX, TensorFlow Lite, or WebGPU/WebNN-compatible runtime.

Classical fallback:

- Segment the largest hand-like contour.
- Compute convex hull and convexity defects.
- Fingertip candidates are hull points around deep defects.
- This is fast and useful for debug, but it does not reliably identify each finger without pose assumptions.

## Finger State Algorithm

For each finger, use the landmark chain:

```text
Thumb: 1,2,3,4
Index: 5,6,7,8
Middle: 9,10,11,12
Ring: 13,14,15,16
Pinky: 17,18,19,20
```

Joint angle:

```text
theta = acos( dot(a - b, c - b) / (|a - b| * |c - b|) )
```

Curl score:

```text
meanAngle = average(PIP/IP angles)
curl = clamp((155 - meanAngle) / 75, 0, 1)
extended if curl < openThreshold
curled   if curl > closedThreshold
unknown otherwise
```

Default thresholds are sensitivity-adjusted:

```text
openThreshold   ~= 0.28 to 0.42
closedThreshold ~= 0.56 to 0.72
```

Pseudocode:

```js
for (const finger of fingers) {
  const angles = finger.joints.map(j => angle(prev(j), landmark(j), next(j)));
  const curl = clamp((155 - average(angles)) / 75, 0, 1);
  const calibrated = (curl - openCurl[finger]) / (closedCurl[finger] - openCurl[finger]);
  const state = calibrated < openT ? "extended" : calibrated > closedT ? "curled" : "unknown";
  print(finger.tip.x, finger.tip.y, finger.tip.z, state);
}
```

## UI Specification

Implemented in `web/`:

- Canvas camera feed with overlay.
- Sidebar finger table: name, `x`, `y`, `z`, state.
- FPS, confidence, and source mode.
- Start/stop, open-pose calibration, closed-pose calibration, frame recording.
- Sensitivity, contrast, brightness sliders.
- Source/model selectors and overlay toggles.
- Accessible labels, keyboard-focusable native controls, high-contrast dark UI.

## Calibration Routine

1. Start tracking.
2. Hold a flat open hand and click `Open Pose`.
3. Make a fist and click `Closed Pose`.
4. Move the sensitivity slider until ambiguous finger states settle.
5. Repeat calibration if brightness/gain, camera distance, or hand orientation changes.

Native IR tuning:

- Reduce exposure/gain if the hand saturates to white.
- Increase contrast or CLAHE if the hand blends into the background.
- Prefer a dark, non-reflective background for classical CV.

## Performance Targets

Start with:

- 640x480 at 30 FPS for capture.
- 640x480 or lower for native classical CV.
- 960x540 max for browser MediaPipe on integrated GPUs.

Optimizations:

- Use MediaPipe GPU delegate where supported.
- Downsample for detection, draw overlays at display resolution.
- Run model inference in a Web Worker or native helper if the UI stutters.
- Quantize or distill a custom model for IR.
- Avoid batching for live tracking; prioritize low latency.
- Use WebRTC instead of MJPEG for production bandwidth and latency.

## Testing And Validation

Run the pure finger-state unit tests:

```powershell
node --test tests\finger-state.test.mjs
```

Run the Python gesture recognition tests and syntax check:

```powershell
python -m unittest discover -s tests -p "test_*.py"
python -m py_compile camera.py hand_tracker.py gesture_detector.py main.py
python main.py --max-frames 120 --print-every 0
```

Native smoke test:

```powershell
python -m py_compile native\ir_mjpeg_server.py
python native\ir_mjpeg_server.py --camera 0 --backend dshow
```

Validation metrics:

- Per-finger state accuracy: extended/curled/unknown.
- Landmark pixel error against labeled frames.
- FPS, dropped frames, and end-to-end latency.
- Confusion matrix by finger and pose.

Suggested test harness:

- Record 20-50 frames for open hand, fist, one-finger, two-finger, and random poses.
- Save expected per-finger states in JSON.
- Replay frames through the model/classical pipeline.
- Report accuracy and latency per frame.

## Privacy And Security

- The prototype processes locally.
- Browser mode sends frames only to the in-page model runtime, but the MediaPipe package/model are loaded from CDNs unless you vendor them locally.
- Native mode binds to `127.0.0.1` by default.
- For network access, use HTTPS/WSS, authentication, and explicit user consent.
- Do not expose biometric/IR streams on a public interface.

Secure local WebSocket direction for a future version:

```text
wss://127.0.0.1:<port>
short-lived local token
origin check
JSON geometry messages
binary frame transport only when needed
```

## Troubleshooting

- IR camera missing: try native mode, alternate camera indices, `dshow` vs `msmf`, OS camera privacy settings, and OEM drivers.
- Windows Hello camera locked: use a dedicated external IR/UVC camera; many built-in modules are intentionally unavailable.
- FaceID/TrueDepth locked: raw IR/depth streams are platform-restricted.
- Browser camera fails: serve from `localhost`, not `file://`, and grant camera permission.
- Low contrast: enable CLAHE, increase contrast, reduce ambient IR noise, use a dark background.
- Saturation: lower exposure/gain in the camera driver if available.
- MediaPipe misses hands on IR: tune preprocessing, try RGB camera first, collect IR data for fine-tuning.
- Classical CV detects background: simplify the background, adjust lighting, reduce reflections.
- Overlay offset: check mirror/flip settings in the UI and native server.

## Milestones

1. Prototype capture: confirm browser or native can see the target camera.
2. Overlay: verify frame, outline, landmarks/fingertips, and JSON state.
3. Finger logic: calibrate open/closed thresholds and test common poses.
4. UI polish: tune controls, record frames, and improve diagnostics.
5. Model improvement: fine-tune or replace MediaPipe if IR accuracy is poor.
6. Packaging: add Electron/native helper or a platform-native capture service.

## Project Files

```text
web/index.html              UI shell
web/styles.css              App layout and styling
web/app.js                  Capture, rendering, MediaPipe integration
web/finger-state.js         Testable finger-angle/state math
camera.py                   OpenCV webcam wrapper for the Python app
hand_tracker.py             MediaPipe Hands tracker and landmark exporter
gesture_detector.py         Finger state and gesture detector
main.py                     Real-time Python desktop app entry point
requirements.txt            Python dependencies for the desktop tracker
native/ir_mjpeg_server.py   OpenCV capture, preprocessing, classical CV, Flask server
native/requirements.txt     Python dependencies
tests/finger-state.test.mjs Unit tests for finger-state math
tests/test_gesture_detector.py Unit tests for Python gesture names
electron-example/           Minimal desktop shell
```

## Next Hardware Details To Tailor

To tune this for your exact laptop, collect:

- OS version and laptop model.
- Whether the IR camera appears in Device Manager or browser camera selection.
- Whether native software/drivers can be installed.
- Preferred browser.
- Target FPS/latency.
- Whether processing must remain local.
- A few IR frames or a short clip.
