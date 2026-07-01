"""
Finger state and gesture recognition from MediaPipe hand landmarks.

The detector returns a compact, JSON-friendly result with per-finger states and
the recognized gesture name. The output is intentionally independent from the
camera and drawing code so it can later be exported to an ESP32.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import acos, degrees, sqrt
from typing import Any, Mapping


FINGER_CHAINS = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}

FINGER_DISPLAY_NAMES = {
    "thumb": "Thumb",
    "index": "Index Finger",
    "middle": "Middle Finger",
    "ring": "Ring Finger",
    "pinky": "Pinky Finger",
}


@dataclass(frozen=True, slots=True)
class FingerState:
    name: str
    display_name: str
    extended: bool
    state: str
    curl: float
    angle: float

    def as_dict(self) -> dict[str, float | bool | str]:
        return {
            "name": self.name,
            "display_name": self.display_name,
            "extended": self.extended,
            "state": self.state,
            "curl": self.curl,
            "angle": self.angle,
        }


@dataclass(frozen=True, slots=True)
class GestureResult:
    finger_states: dict[str, FingerState]
    gesture: str

    def as_dict(self) -> dict[str, object]:
        return {
            "gesture": self.gesture,
            "finger_states": {
                name: state.as_dict() for name, state in self.finger_states.items()
            },
        }


class GestureDetector:
    """Classifies finger extension and a small set of common gestures."""

    def __init__(
        self,
        extended_angle_threshold: float = 150.0,
        extended_distance_ratio: float = 1.18,
    ) -> None:
        self.extended_angle_threshold = extended_angle_threshold
        self.extended_distance_ratio = extended_distance_ratio

    def detect(self, hand: Any) -> GestureResult:
        """Return per-finger states and the best gesture label for a hand."""

        landmarks = hand.landmarks
        finger_states = {
            name: self._finger_state(name, chain, landmarks)
            for name, chain in FINGER_CHAINS.items()
        }
        gesture = self.recognize_gesture(
            {name: state.extended for name, state in finger_states.items()}
        )
        return GestureResult(finger_states=finger_states, gesture=gesture)

    def recognize_gesture(self, extended: Mapping[str, bool]) -> str:
        """Recognize the required gestures from boolean finger states."""

        thumb = bool(extended.get("thumb"))
        index = bool(extended.get("index"))
        middle = bool(extended.get("middle"))
        ring = bool(extended.get("ring"))
        pinky = bool(extended.get("pinky"))

        if thumb and index and middle and ring and pinky:
            return "Open Hand"
        if not thumb and not index and not middle and not ring and not pinky:
            return "Closed Fist"
        if thumb and not index and not middle and not ring and not pinky:
            return "Thumbs Up"
        if index and middle and not ring and not pinky:
            return "Peace Sign"
        if index and not middle and not ring and not pinky:
            return "Pointing"
        return "Unknown"

    def _finger_state(
        self,
        name: str,
        chain: tuple[int, int, int, int],
        landmarks: Any,
    ) -> FingerState:
        base, joint_a, joint_b, tip = chain
        wrist = landmarks[0]
        first_angle = _angle(landmarks[base], landmarks[joint_a], landmarks[joint_b])
        second_angle = _angle(landmarks[joint_a], landmarks[joint_b], landmarks[tip])
        average_angle = (first_angle + second_angle) / 2.0

        distance_to_tip = _distance(wrist, landmarks[tip])
        distance_to_base_joint = max(1e-6, _distance(wrist, landmarks[joint_a]))
        distance_ratio = distance_to_tip / distance_to_base_joint

        extended = (
            average_angle >= self.extended_angle_threshold
            and distance_ratio >= self.extended_distance_ratio
        )
        curl = _clamp((180.0 - average_angle) / 90.0, 0.0, 1.0)
        state = "Extended" if extended else "Folded"
        return FingerState(
            name=name,
            display_name=FINGER_DISPLAY_NAMES[name],
            extended=extended,
            state=state,
            curl=curl,
            angle=average_angle,
        )


def _point(point: Any) -> tuple[float, float, float]:
    return (
        float(getattr(point, "x")),
        float(getattr(point, "y")),
        float(getattr(point, "z", 0.0)),
    )


def _distance(a: Any, b: Any) -> float:
    ax, ay, az = _point(a)
    bx, by, bz = _point(b)
    return sqrt((ax - bx) ** 2 + (ay - by) ** 2 + (az - bz) ** 2)


def _angle(a: Any, b: Any, c: Any) -> float:
    ax, ay, az = _point(a)
    bx, by, bz = _point(b)
    cx, cy, cz = _point(c)

    ba = (ax - bx, ay - by, az - bz)
    bc = (cx - bx, cy - by, cz - bz)
    ba_length = sqrt(sum(component * component for component in ba))
    bc_length = sqrt(sum(component * component for component in bc))
    denominator = max(1e-6, ba_length * bc_length)
    cosine = sum(ba_i * bc_i for ba_i, bc_i in zip(ba, bc, strict=True)) / denominator
    return degrees(acos(_clamp(cosine, -1.0, 1.0)))


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))
