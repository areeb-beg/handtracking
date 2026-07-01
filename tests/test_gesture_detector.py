import unittest
from types import SimpleNamespace

from gesture_detector import GestureDetector


def landmark(x, y, z=0.0):
    return SimpleNamespace(x=x, y=y, z=z)


def synthetic_hand(extended=True):
    landmarks = [landmark(0.0, 0.0) for _ in range(21)]
    chains = {
        "thumb": (1, 2, 3, 4, 0.06),
        "index": (5, 6, 7, 8, 0.02),
        "middle": (9, 10, 11, 12, 0.0),
        "ring": (13, 14, 15, 16, -0.02),
        "pinky": (17, 18, 19, 20, -0.04),
    }

    for base, joint_a, joint_b, tip, x in chains.values():
        if extended:
            landmarks[base] = landmark(x, -0.10)
            landmarks[joint_a] = landmark(x, -0.22)
            landmarks[joint_b] = landmark(x, -0.34)
            landmarks[tip] = landmark(x, -0.46)
        else:
            landmarks[base] = landmark(x, -0.10)
            landmarks[joint_a] = landmark(x, -0.20)
            landmarks[joint_b] = landmark(x, -0.10)
            landmarks[tip] = landmark(x, -0.02)

    return SimpleNamespace(landmarks=landmarks)


class GestureDetectorTests(unittest.TestCase):
    def setUp(self):
        self.detector = GestureDetector()

    def test_recognizes_required_gestures(self):
        cases = [
            (
                {
                    "thumb": True,
                    "index": True,
                    "middle": True,
                    "ring": True,
                    "pinky": True,
                },
                "Open Hand",
            ),
            (
                {
                    "thumb": False,
                    "index": False,
                    "middle": False,
                    "ring": False,
                    "pinky": False,
                },
                "Closed Fist",
            ),
            (
                {
                    "thumb": False,
                    "index": True,
                    "middle": False,
                    "ring": False,
                    "pinky": False,
                },
                "Pointing",
            ),
            (
                {
                    "thumb": True,
                    "index": False,
                    "middle": False,
                    "ring": False,
                    "pinky": False,
                },
                "Thumbs Up",
            ),
            (
                {
                    "thumb": False,
                    "index": True,
                    "middle": True,
                    "ring": False,
                    "pinky": False,
                },
                "Peace Sign",
            ),
        ]

        for finger_states, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(
                    self.detector.recognize_gesture(finger_states),
                    expected,
                )

    def test_detects_synthetic_open_hand_and_fist(self):
        open_result = self.detector.detect(synthetic_hand(extended=True))
        fist_result = self.detector.detect(synthetic_hand(extended=False))

        self.assertEqual(open_result.gesture, "Open Hand")
        self.assertEqual(fist_result.gesture, "Closed Fist")
        self.assertTrue(all(state.extended for state in open_result.finger_states.values()))
        self.assertTrue(all(not state.extended for state in fist_result.finger_states.values()))


if __name__ == "__main__":
    unittest.main()
