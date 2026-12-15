from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from snooker_view_preprocess.extractor import extract_video, sample_times


class ExtractorTests(unittest.TestCase):
    def test_sample_times_respect_edge_margin(self):
        self.assertEqual(sample_times(100.0, (0.2, 0.5, 0.8), 1.0), (20.0, 50.0, 80.0))
        self.assertEqual(sample_times(3.0, (0.2, 0.5, 0.8), 1.0), (1.0, 1.5, 2.0))

    def test_sample_times_reject_invalid_duration(self):
        with self.assertRaises(ValueError):
            sample_times(0.0, (0.5,), 0.1)

    def test_extract_video_is_resumable(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            video = tmp_path / "scene-0001.mkv"
            video.touch()
            output = tmp_path / "frames"
            calls = []

            def fake_extract(_video, output_path, timestamp, **_kwargs):
                calls.append(timestamp)
                Path(output_path).write_bytes(b"jpeg")

            with patch("snooker_view_preprocess.extractor.probe_duration", return_value=10.0), patch(
                "snooker_view_preprocess.extractor.extract_frame", side_effect=fake_extract
            ):
                first = extract_video(video, output, ratios=(0.2, 0.5, 0.8), edge_margin=0.1)
                second = extract_video(video, output, ratios=(0.2, 0.5, 0.8), edge_margin=0.1)

            self.assertEqual([row["status"] for row in first], ["created"] * 3)
            self.assertEqual([row["status"] for row in second], ["skipped"] * 3)
            self.assertEqual(calls, [2.0, 5.0, 8.0])
            self.assertFalse(list(output.rglob("*.partial.jpg")))
