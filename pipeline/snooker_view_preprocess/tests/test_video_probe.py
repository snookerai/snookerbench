import json
import unittest
from unittest.mock import patch

from snooker_view_preprocess.video_probe import probe_duration


class VideoProbeTests(unittest.TestCase):
    def test_probe_duration_parses_ffprobe_json(self):
        class Result:
            stdout = json.dumps({"format": {"duration": "12.75"}})

        with patch("subprocess.run", return_value=Result()):
            self.assertEqual(probe_duration("scene.mkv"), 12.75)

    def test_probe_duration_rejects_missing_duration(self):
        class Result:
            stdout = json.dumps({"format": {}})

        with patch("subprocess.run", return_value=Result()):
            with self.assertRaisesRegex(ValueError, "duration"):
                probe_duration("scene.mkv")
