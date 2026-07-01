import unittest
from types import SimpleNamespace

from hand_tracker import build_tracking_result


def landmark(index):
    return SimpleNamespace(
        x=index / 20,
        y=(20 - index) / 20,
        z=-index / 100,
    )


class HandTrackerExportTests(unittest.TestCase):
    def test_build_tracking_result_exports_all_21_landmarks(self):
        result = build_tracking_result(
            raw_landmarks=[landmark(index) for index in range(21)],
            handedness="Right",
            confidence=0.91,
            image_width=640,
            image_height=480,
        )

        payload = result.as_dict()

        self.assertEqual(payload["handedness"], "Right")
        self.assertEqual(payload["confidence"], 0.91)
        self.assertEqual(len(payload["landmarks"]), 21)
        self.assertEqual(payload["landmarks"][20]["id"], 20)
        self.assertEqual(payload["landmarks"][20]["pixel_x"], 639)
        self.assertEqual(payload["landmarks"][20]["pixel_y"], 0)

    def test_build_tracking_result_requires_21_landmarks(self):
        with self.assertRaisesRegex(ValueError, "Expected 21"):
            build_tracking_result(
                raw_landmarks=[landmark(index) for index in range(20)],
                handedness="Right",
                confidence=0.91,
                image_width=640,
                image_height=480,
            )


if __name__ == "__main__":
    unittest.main()
