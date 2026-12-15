import csv
import tempfile
import unittest
from pathlib import Path

from snooker_replay_detector.matcher import MatchResult
from snooker_replay_detector.pipeline import build_label_row, scan_clips, write_label_csv


class PipelineTests(unittest.TestCase):
    def test_scan_clips_isolates_a_broken_video_and_sorts_results(self):
        """Catches one corrupt scene aborting all parallel replay detection."""
        clips = [Path("scene-0002.mkv"), Path("scene-0001.mkv")]

        def scan_one(path):
            if path.name == "scene-0002.mkv":
                raise ValueError("cannot decode")
            return MatchResult(True, 0.0002, 5, 0.2, 1, 12)

        rows = scan_clips(clips, scan_one, workers=2)

        self.assertEqual([row["scene"] for row in rows], ["scene-0001", "scene-0002"])
        self.assertEqual(rows[0]["status"], "matched")
        self.assertEqual(rows[1]["status"], "failed")
        self.assertIn("cannot decode", rows[1]["error"])

    def test_scan_clips_records_evidence_without_changing_the_auxiliary_label(self):
        """Catches evidence generation dropping or replacing the replay tag."""
        result = MatchResult(True, 0.0002, 5, 0.2, 0, 20)

        rows = scan_clips(
            [Path("scene-0031.mkv")],
            lambda _: result,
            workers=1,
            on_match=lambda path, _: Path("evidence") / f"{path.stem}.jpg",
        )

        self.assertEqual(rows[0]["auxiliary_labels"], "replay")
        self.assertEqual(rows[0]["evidence_path"], "evidence/scene-0031.jpg")

    def test_build_label_row_uses_an_independent_auxiliary_namespace(self):
        """Catches replay detection overwriting the exclusive camera-view label."""
        result = MatchResult(True, 0.0002, 5, 0.2, 0, 20)

        row = build_label_row(Path("scene-0031.mkv"), result)

        self.assertEqual(row.get("scene"), "scene-0031")
        self.assertEqual(row.get("label_namespace"), "auxiliary")
        self.assertEqual(row.get("auxiliary_labels"), "replay")
        self.assertNotIn("final_label", row)

    def test_write_label_csv_records_positive_and_negative_scenes(self):
        """Catches output that cannot be audited or thresholded again later."""
        rows = [
            build_label_row(
                Path("scene-0031.mkv"),
                MatchResult(True, 0.0002, 5, 0.2, 0, 20),
            ),
            build_label_row(
                Path("scene-0032.mkv"),
                MatchResult(False, 0.12, 9, 0.36, 1, 20),
            ),
        ]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "replay_labels.csv"

            write_label_csv(rows, output)

            self.assertTrue(output.exists())
            with output.open(newline="", encoding="utf-8") as handle:
                saved = list(csv.DictReader(handle))
        self.assertEqual(len(saved), 2)
        self.assertEqual(saved[0]["auxiliary_labels"], "replay")
        self.assertEqual(saved[1]["auxiliary_labels"], "")
        self.assertEqual(saved[1]["status"], "not_matched")


if __name__ == "__main__":
    unittest.main()
