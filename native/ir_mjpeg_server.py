"""
Native IR capture fallback for the IR Hand Tracker web UI.

The server exposes:
  GET /              static web UI from ../web
  GET /video.mjpg    MJPEG stream for the browser
  GET /api/state     latest classical-CV hand outline and fingertip estimate

Example:
  python native/ir_mjpeg_server.py --camera 0 --backend dshow --width 640 --height 480
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from flask import Flask, Response, jsonify, send_from_directory


ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "web"


BACKENDS = {
    "auto": 0,
    "dshow": cv2.CAP_DSHOW,
    "msmf": cv2.CAP_MSMF,
    "avfoundation": cv2.CAP_AVFOUNDATION,
    "v4l2": cv2.CAP_V4L2,
}


@dataclass
class SharedFrame:
    lock: threading.Lock = field(default_factory=threading.Lock)
    frame: np.ndarray | None = None
    jpeg: bytes | None = None
    state: dict[str, Any] = field(default_factory=lambda: {"ok": False, "error": "No frame yet"})
    stopped: bool = False


def create_app(shared: SharedFrame) -> Flask:
    app = Flask(__name__, static_folder=str(WEB_DIR), static_url_path="")

    @app.after_request
    def add_local_cors(response):
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        return response

    @app.get("/")
    def index():
        return send_from_directory(WEB_DIR, "index.html")

    @app.get("/<path:path>")
    def static_files(path: str):
        return send_from_directory(WEB_DIR, path)

    @app.get("/video.mjpg")
    def video_mjpeg():
        return Response(
            mjpeg_frames(shared),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    @app.get("/api/state")
    def state():
        with shared.lock:
            return jsonify(shared.state)

    return app


def mjpeg_frames(shared: SharedFrame):
    while not shared.stopped:
        with shared.lock:
            jpeg = shared.jpeg

        if jpeg:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
        else:
            time.sleep(0.05)

        time.sleep(0.015)


def capture_loop(shared: SharedFrame, args: argparse.Namespace) -> None:
    backend = BACKENDS[args.backend]
    capture = cv2.VideoCapture(args.camera, backend) if backend else cv2.VideoCapture(args.camera)

    if args.width:
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if args.height:
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if args.fps:
        capture.set(cv2.CAP_PROP_FPS, args.fps)

    if not capture.isOpened():
        with shared.lock:
            shared.state = {
                "ok": False,
                "error": f"Could not open camera {args.camera} with backend {args.backend}",
            }
        return

    while not shared.stopped:
        ok, frame = capture.read()
        if not ok or frame is None:
            with shared.lock:
                shared.state = {"ok": False, "error": "Camera returned no frame"}
            time.sleep(0.05)
            continue

        processed = preprocess_ir_frame(frame, args)
        state = detect_hand_classical(processed)

        display = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)
        if args.draw_debug:
            draw_debug_overlay(display, state)

        encoded, buffer = cv2.imencode(".jpg", display, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if not encoded:
            continue

        with shared.lock:
            shared.frame = display
            shared.jpeg = buffer.tobytes()
            shared.state = state

    capture.release()


def preprocess_ir_frame(frame: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    if frame.ndim == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame.copy()

    if args.rotate:
        gray = rotate_frame(gray, args.rotate)

    if args.flip:
        gray = cv2.flip(gray, 1)

    gray = cv2.resize(gray, (args.process_width, args.process_height), interpolation=cv2.INTER_AREA)
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)

    if args.clahe:
        clahe = cv2.createCLAHE(clipLimit=args.clahe_clip, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

    if args.blur > 0:
        kernel = args.blur if args.blur % 2 == 1 else args.blur + 1
        gray = cv2.GaussianBlur(gray, (kernel, kernel), 0)

    return gray


def rotate_frame(frame: np.ndarray, degrees: int) -> np.ndarray:
    normalized = degrees % 360
    if normalized == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if normalized == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if normalized == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def detect_hand_classical(gray: np.ndarray) -> dict[str, Any]:
    height, width = gray.shape[:2]
    thresholded = segment_hand(gray)
    contours, _ = cv2.findContours(thresholded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return {
            "ok": True,
            "width": width,
            "height": height,
            "confidence": 0.0,
            "finger_count": 0,
            "outline": [],
            "fingertips": [],
        }

    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    min_area = width * height * 0.025

    if area < min_area:
        return {
            "ok": True,
            "width": width,
            "height": height,
            "confidence": 0.0,
            "finger_count": 0,
            "outline": [],
            "fingertips": [],
            "area": area,
        }

    epsilon = 0.006 * cv2.arcLength(contour, True)
    outline = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
    hull_indices = cv2.convexHull(contour, returnPoints=False)
    hull_points = cv2.convexHull(contour, returnPoints=True).reshape(-1, 2)
    fingertips = fingertip_candidates(contour, hull_indices, hull_points, width, height)

    return {
        "ok": True,
        "width": width,
        "height": height,
        "confidence": min(1.0, area / (width * height * 0.22)),
        "finger_count": len(fingertips),
        "outline": points_to_json(outline),
        "fingertips": points_to_json(np.asarray(fingertips, dtype=np.int32)),
        "area": area,
    }


def segment_hand(gray: np.ndarray) -> np.ndarray:
    equalized = cv2.equalizeHist(gray)
    _, otsu = cv2.threshold(equalized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # IR streams vary: hands may be bright or dark depending on emitter/camera pairing.
    white_ratio = float(np.count_nonzero(otsu)) / otsu.size
    if white_ratio > 0.65:
        otsu = cv2.bitwise_not(otsu)

    kernel = np.ones((5, 5), np.uint8)
    opened = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, kernel, iterations=1)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=2)
    return closed


def fingertip_candidates(
    contour: np.ndarray,
    hull_indices: np.ndarray | None,
    hull_points: np.ndarray,
    width: int,
    height: int,
) -> list[tuple[int, int]]:
    if hull_indices is None or len(hull_indices) < 4:
        return []

    defects = cv2.convexityDefects(contour, hull_indices)
    candidate_points: list[tuple[int, int]] = []

    if defects is not None:
        for defect in defects[:, 0]:
            start_index, end_index, far_index, depth = defect
            start = tuple(int(v) for v in contour[start_index][0])
            end = tuple(int(v) for v in contour[end_index][0])
            far = tuple(int(v) for v in contour[far_index][0])

            angle = triangle_angle(start, far, end)
            depth_pixels = depth / 256.0
            if angle < 85 and depth_pixels > height * 0.025:
                candidate_points.extend([start, end])

    if not candidate_points:
        candidate_points = [tuple(int(v) for v in point) for point in hull_points]

    palm_y_cutoff = height * 0.86
    high_points = [point for point in candidate_points if point[1] < palm_y_cutoff]
    merged = merge_close_points(high_points, min_distance=max(width, height) * 0.045)

    # Sort left-to-right for stable display; true finger identity needs landmarks or calibration.
    merged.sort(key=lambda point: point[0])
    return merged[:5]


def merge_close_points(
    points: list[tuple[int, int]],
    min_distance: float,
) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []

    for point in sorted(points, key=lambda p: p[1]):
        if all(np.hypot(point[0] - kept[0], point[1] - kept[1]) >= min_distance for kept in merged):
            merged.append(point)

    return merged


def triangle_angle(a: tuple[int, int], b: tuple[int, int], c: tuple[int, int]) -> float:
    ba = np.array([a[0] - b[0], a[1] - b[1]], dtype=np.float32)
    bc = np.array([c[0] - b[0], c[1] - b[1]], dtype=np.float32)
    denom = max(1e-6, float(np.linalg.norm(ba) * np.linalg.norm(bc)))
    cosine = float(np.dot(ba, bc) / denom)
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def points_to_json(points: np.ndarray) -> list[dict[str, int]]:
    return [{"x": int(point[0]), "y": int(point[1])} for point in points]


def draw_debug_overlay(frame: np.ndarray, state: dict[str, Any]) -> None:
    outline = np.array([[point["x"], point["y"]] for point in state.get("outline", [])], dtype=np.int32)
    if outline.size:
        cv2.polylines(frame, [outline], True, (69, 199, 183), 2)

    for point in state.get("fingertips", []):
        cv2.circle(frame, (point["x"], point["y"]), 7, (103, 224, 163), -1)

    cv2.putText(
        frame,
        f"fingers={state.get('finger_count', 0)} conf={state.get('confidence', 0):.2f}",
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (242, 183, 94),
        2,
        cv2.LINE_AA,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="OpenCV IR MJPEG streamer")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    parser.add_argument(
        "--backend",
        choices=sorted(BACKENDS),
        default="dshow",
        help="OpenCV capture backend",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--process-width", type=int, default=640)
    parser.add_argument("--process-height", type=int, default=480)
    parser.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=0)
    parser.add_argument("--flip", action="store_true", help="Flip native frame horizontally")
    parser.add_argument("--clahe", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--clahe-clip", type=float, default=2.0)
    parser.add_argument("--blur", type=int, default=5)
    parser.add_argument("--draw-debug", action=argparse.BooleanOptionalAction, default=False)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    shared = SharedFrame()

    thread = threading.Thread(target=capture_loop, args=(shared, args), daemon=True)
    thread.start()

    app = create_app(shared)
    print(json.dumps({"url": f"http://{args.host}:{args.port}", "camera": args.camera, "backend": args.backend}))

    try:
        app.run(host=args.host, port=args.port, threaded=True)
    finally:
        shared.stopped = True
        thread.join(timeout=1.0)


if __name__ == "__main__":
    main()
