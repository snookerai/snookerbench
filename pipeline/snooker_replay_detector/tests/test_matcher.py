import unittest

import numpy as np

from snooker_replay_detector.matcher import find_best_match, normalized_mse


class MatcherTests(unittest.TestCase):
    def test_normalized_mse_is_zero_for_the_same_image(self):
        """Catches a matcher that changes scale or channel order inconsistently."""
        image = np.full((18, 32, 3), 127, dtype=np.uint8)

        self.assertEqual(normalized_mse(image, image, size=(16, 9)), 0.0)

    def test_find_best_match_checks_every_supplied_frame(self):
        """Catches sampling logic that skips a short replay bumper frame."""
        template = np.zeros((18, 32, 3), dtype=np.uint8)
        template[:, 8:24] = (20, 180, 240)
        frames = [
            (index, np.full((18, 32, 3), index * 8, dtype=np.uint8))
            for index in range(10)
        ]
        frames[6] = (6, template.copy())

        result = find_best_match(frames, [template], threshold=0.001, fps=25.0)

        self.assertTrue(result.matched)
        self.assertEqual(result.frame_index, 6)
        self.assertEqual(result.template_index, 0)
        self.assertEqual(result.frames_checked, 10)
        self.assertAlmostEqual(result.time_seconds, 0.24)

    def test_find_best_match_reports_the_nearest_frame_when_threshold_is_not_met(self):
        """Catches failures that discard useful calibration evidence for negatives."""
        template = np.zeros((18, 32, 3), dtype=np.uint8)
        frames = [
            (0, np.full((18, 32, 3), 255, dtype=np.uint8)),
            (1, np.full((18, 32, 3), 64, dtype=np.uint8)),
        ]

        result = find_best_match(frames, [template], threshold=0.001, fps=25.0)

        self.assertFalse(result.matched)
        self.assertEqual(result.frame_index, 1)
        self.assertGreater(result.mse, 0.001)


if __name__ == "__main__":
    unittest.main()
