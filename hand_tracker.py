"""
MediaPipe Hands tracking for the desktop webcam application.

This module detects one hand, extracts all 21 normalized landmarks, keeps their
pixel coordinates, and draws MediaPipe's landmark skeleton on the live frame.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

try:
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    from mediapipe.tasks.python.vision.core import image as mp_image
except ImportError as exc:  # pragma: no cover - exercised by users without deps
    mp_python = None
    mp_vision = None
    mp_image = None
    _MEDIAPIPE_IMPORT_ERROR = exc
else:
    _MEDIAPIPE_IMPORT_ERROR = None


DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"


@dataclass(frozen=True, slots=True)
class Landmark:
    """One MediaPipe hand landmark in normalized and pixel coordinates."""

    id: int
    x: float
    y: float
    z: float
    pixel_x: int
    pixel_y: int

    def as_dict(self) -> dict[str, float | int]:
        return {
            "id": self.id,
            "x": self.x,
            "y": self.y,
            "z": self.z,
            "pixel_x": self.pixel_x,
            "pixel_y": self.pixel_y,
        }


@dataclass(frozen=True, slots=True)
class HandLandmarks:
    """Reusable hand landmark payload for UI, logging, or ESP32 export."""

    handedness: str
    confidence: float
    image_width: int
    image_height: int
    landmarks: tuple[Landmark, ...]

    def by_id(self, landmark_id: int) -> Landmark:
        return self.landmarks[landmark_id]

    def as_dict(self) -> dict[str, object]:
        return {
            "handedness": self.handedness,
            "confidence": self.confidence,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "landmarks": [landmark.as_dict() for landmark in self.landmarks],
        }


@dataclass(frozen=True, slots=True)
class TrackingResult:
    """A detected hand plus MediaPipe's raw landmarks for drawing."""

    hand: HandLandmarks
    raw_landmarks: Any = field(repr=False, compare=False)

    def as_dict(self) -> dict[str, object]:
        return self.hand.as_dict()


def build_tracking_result(
    raw_landmarks: Any,
    handedness: str,
    confidence: float,
    image_width: int,
    image_height: int,
) -> TrackingResult:
    """Convert MediaPipe's 21 landmarks into the app's reusable data shape."""

    if len(raw_landmarks) != 21:
        raise ValueError(f"Expected 21 hand landmarks, got {len(raw_landmarks)}")

    landmarks = tuple(
            Landmark(
                id=index,
                x=float(landmark.x),
                y=float(landmark.y),
                z=float(landmark.z),
                pixel_x=_normalized_to_pixel(landmark.x, image_width),
                pixel_y=_normalized_to_pixel(landmark.y, image_height),
            )
            for index, landmark in enumerate(raw_landmarks)
    )

    hand = HandLandmarks(
        handedness=handedness,
        confidence=confidence,
        image_width=image_width,
        image_height=image_height,
        landmarks=landmarks,
    )
    return TrackingResult(hand=hand, raw_landmarks=raw_landmarks)


def _normalized_to_pixel(value: float, size: int) -> int:
    return max(0, min(size - 1, int(value * size)))


class HandTracker:
    """MediaPipe Hands wrapper configured for smooth single-hand tracking."""

    def __init__(
        self,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.6,
        min_tracking_confidence: float = 0.6,
        model_complexity: int = 1,
        model_path: str | Path | None = None,
    ) -> None:
        del model_complexity  # Tasks API selects model complexity through the model asset.

        if mp_python is None or mp_vision is None or mp_image is None:
            raise RuntimeError(
                "MediaPipe is required for hand tracking. Install dependencies with "
                "`pip install -r requirements.txt`."
            ) from _MEDIAPIPE_IMPORT_ERROR

        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"MediaPipe hand model not found: {self.model_path}. "
                "Download hand_landmarker.task into the models folder or pass "
                "`--model-path path\\to\\hand_landmarker.task`."
            )

        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
        self._last_timestamp_ms = 0
        self._connections = tuple(
            (connection.start, connection.end)
            for connection in mp_vision.HandLandmarksConnections.HAND_CONNECTIONS
        )

    def process(self, frame_bgr: Any) -> TrackingResult | None:
        """Detect and track a hand in one BGR frame."""

        image_height, image_width = frame_bgr.shape[:2]
        frame_rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        media_image = mp_image.Image(
            image_format=mp_image.ImageFormat.SRGB,
            data=frame_rgb,
        )
        timestamp_ms = self._next_timestamp_ms()
        results = self._landmarker.detect_for_video(media_image, timestamp_ms)

        if not results.hand_landmarks:
            return None

        raw_landmarks = results.hand_landmarks[0]
        handedness = "Unknown"
        confidence = 0.0
        if results.handedness:
            classification = results.handedness[0][0]
            handedness = classification.category_name or "Unknown"
            confidence = float(classification.score)

        return build_tracking_result(
            raw_landmarks=raw_landmarks,
            handedness=handedness,
            confidence=confidence,
            image_width=image_width,
            image_height=image_height,
        )

    def draw_landmarks(self, frame_bgr: Any, result: TrackingResult | None) -> None:
        """Draw all 21 landmarks and MediaPipe skeletal connections."""

        if result is None:
            return

        points = [
            (landmark.pixel_x, landmark.pixel_y)
            for landmark in result.hand.landmarks
        ]

        for start, end in self._connections:
            cv2.line(frame_bgr, points[start], points[end], (88, 205, 255), 2, cv2.LINE_AA)

        for point in points:
            cv2.circle(frame_bgr, point, 4, (75, 235, 120), -1, cv2.LINE_AA)

    def _next_timestamp_ms(self) -> int:
        timestamp_ms = int(time.monotonic() * 1000)
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms
        return timestamp_ms

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()
