"""
Run the real-time MediaPipe hand tracking desktop application.

Press q or Escape in the video window to stop the app.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import cv2

from camera import BACKENDS, Camera, CameraConfig
from gesture_detector import FINGER_DISPLAY_NAMES, GestureDetector, GestureResult
from hand_tracker import HandLandmarks, HandTracker, TrackingResult


WINDOW_NAME = "Real-Time Hand Tracking"


class FPSCounter:
    """Smoothed FPS counter for stable display."""

    def __init__(self, smoothing: float = 0.9) -> None:
        self.smoothing = smoothing
        self._last_time = time.perf_counter()
        self.fps = 0.0

    def tick(self) -> float:
        now = time.perf_counter()
        elapsed = max(1e-6, now - self._last_time)
        self._last_time = now
        instant_fps = 1.0 / elapsed
        if self.fps == 0.0:
            self.fps = instant_fps
        else:
            self.fps = self.smoothing * self.fps + (1.0 - self.smoothing) * instant_fps
        return self.fps


def build_export_packet(
    hand: HandLandmarks,
    gesture_result: GestureResult,
    fps: float,
) -> dict[str, Any]:
    """Create the JSON-friendly packet intended for future ESP32 export."""

    return {
        "timestamp": time.time(),
        "fps": round(fps, 2),
        "gesture": gesture_result.gesture,
        "finger_states": {
            name: state.as_dict()
            for name, state in gesture_result.finger_states.items()
        },
        "hand": hand.as_dict(),
    }


def draw_overlay(
    frame: Any,
    fps: float,
    tracking_result: TrackingResult | None,
    gesture_result: GestureResult | None,
) -> None:
    """Draw FPS, finger states, and gesture name on the live camera feed."""

    cv2.rectangle(frame, (0, 0), (360, 220), (18, 18, 18), thickness=-1)
    cv2.putText(
        frame,
        f"FPS: {fps:5.1f}",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (80, 220, 120) if fps >= 20 else (80, 170, 255),
        2,
        cv2.LINE_AA,
    )

    if tracking_result is None or gesture_result is None:
        cv2.putText(
            frame,
            "No hand detected",
            (12, 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (80, 170, 255),
            2,
            cv2.LINE_AA,
        )
        return

    cv2.putText(
        frame,
        f"Gesture: {gesture_result.gesture}",
        (12, 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    y = 94
    for name in FINGER_DISPLAY_NAMES:
        state = gesture_result.finger_states[name]
        color = (90, 230, 140) if state.extended else (120, 170, 255)
        cv2.putText(
            frame,
            f"{state.display_name}: {state.state}",
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
        y += 28


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time MediaPipe hand tracker")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    parser.add_argument("--width", type=int, default=640, help="Capture width")
    parser.add_argument("--height", type=int, default=480, help="Capture height")
    parser.add_argument("--fps", type=int, default=30, help="Requested camera FPS")
    parser.add_argument(
        "--backend",
        choices=sorted(BACKENDS),
        default="auto",
        help="OpenCV capture backend",
    )
    parser.add_argument(
        "--no-mirror",
        dest="mirror",
        action="store_false",
        help="Disable horizontal mirroring of the laptop camera feed",
    )
    parser.add_argument(
        "--min-detection-confidence",
        type=float,
        default=0.6,
        help="MediaPipe hand detection confidence threshold",
    )
    parser.add_argument(
        "--min-tracking-confidence",
        type=float,
        default=0.6,
        help="MediaPipe hand tracking confidence threshold",
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help="Path to MediaPipe hand_landmarker.task model asset",
    )
    parser.add_argument(
        "--print-every",
        type=int,
        default=30,
        help="Print landmark/debug JSON every N frames. Use 0 to disable.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Stop automatically after N frames. Use 0 to run until q or Esc.",
    )
    parser.set_defaults(mirror=True)
    return parser.parse_args()


def run(args: argparse.Namespace) -> None:
    camera_config = CameraConfig(
        index=args.camera,
        width=args.width,
        height=args.height,
        fps=args.fps,
        backend=args.backend,
        mirror=args.mirror,
    )
    camera = Camera(camera_config)
    tracker = HandTracker(
        max_num_hands=1,
        min_detection_confidence=args.min_detection_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
        model_path=args.model_path,
    )
    detector = GestureDetector()
    fps_counter = FPSCounter()

    try:
        camera.open()
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        frame_number = 0

        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                time.sleep(0.01)
                continue

            frame_number += 1
            tracking_result = tracker.process(frame)
            gesture_result = None

            if tracking_result is not None:
                tracker.draw_landmarks(frame, tracking_result)
                gesture_result = detector.detect(tracking_result.hand)

            fps = fps_counter.tick()
            draw_overlay(frame, fps, tracking_result, gesture_result)

            if (
                tracking_result is not None
                and gesture_result is not None
                and args.print_every > 0
                and frame_number % args.print_every == 0
            ):
                packet = build_export_packet(tracking_result.hand, gesture_result, fps)
                print(json.dumps(packet, separators=(",", ":")), flush=True)

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if args.max_frames > 0 and frame_number >= args.max_frames:
                break
    finally:
        tracker.close()
        camera.release()
        cv2.destroyAllWindows()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
