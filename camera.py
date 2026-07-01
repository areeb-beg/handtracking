"""
Camera access utilities for the real-time hand tracking app.

The Camera class keeps OpenCV capture setup in one place so the rest of the
application can focus on tracking and gesture logic.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


BACKENDS = {
    "auto": 0,
    "dshow": cv2.CAP_DSHOW,
    "msmf": cv2.CAP_MSMF,
    "avfoundation": cv2.CAP_AVFOUNDATION,
    "v4l2": cv2.CAP_V4L2,
}


@dataclass(slots=True)
class CameraConfig:
    """Configuration for the default laptop webcam capture path."""

    index: int = 0
    width: int = 640
    height: int = 480
    fps: int = 30
    backend: str = "auto"
    mirror: bool = True


class Camera:
    """Small OpenCV webcam wrapper with low-latency defaults."""

    def __init__(self, config: CameraConfig | None = None) -> None:
        self.config = config or CameraConfig()
        self._capture: cv2.VideoCapture | None = None

    def open(self) -> None:
        """Open the configured camera and apply capture properties."""

        backend = BACKENDS.get(self.config.backend)
        if backend is None:
            raise ValueError(f"Unsupported camera backend: {self.config.backend}")

        if backend:
            capture = cv2.VideoCapture(self.config.index, backend)
        else:
            capture = cv2.VideoCapture(self.config.index)

        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
        capture.set(cv2.CAP_PROP_FPS, self.config.fps)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not capture.isOpened():
            capture.release()
            raise RuntimeError(
                f"Could not open camera {self.config.index} with backend "
                f"{self.config.backend}. Try --backend dshow or --backend msmf on Windows."
            )

        self._capture = capture

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Read one frame from the camera."""

        if self._capture is None:
            raise RuntimeError("Camera.open() must be called before Camera.read().")

        ok, frame = self._capture.read()
        if not ok or frame is None:
            return False, None

        if self.config.mirror:
            frame = cv2.flip(frame, 1)

        return True, frame

    @property
    def is_open(self) -> bool:
        return self._capture is not None and self._capture.isOpened()

    def release(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self) -> "Camera":
        self.open()
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.release()
