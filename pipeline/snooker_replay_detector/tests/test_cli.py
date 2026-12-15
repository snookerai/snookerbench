import csv
import tempfile
import unittest
from pathlib import Path

from snooker_replay_detector.cli import build_parser, run_scan
from snooker_replay_detector.matcher import MatchResult


class CliTests(unittest.TestCase):
    def test_default_threshold_keeps_the_observed_replay_negative_gap(self):
        """Catches a loose default reintroducing false positives on future scans."""
        args = build_parser().parse_args(
            [
                "--clips-dir", "clips",
                "--template", "template.png",
                "--output-dir", "output",
            ]
        )

        self.assertEqual(args.threshold, 0.001)

    def test_run_scan_writes_parallel_auxiliary_labels_and_hit_evidence(self):
        """Catches the command overwriting view labels or omitting replay evidence."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            clips = root / "clips"
            clips.mkdir()
            for name in ("scene-0001.mkv", "scene-0031.mkv"):
                (clips / name).touch()
            template_path = root / "template.png"
            template_path.touch()
            output = root / "output"
            evidence_calls = []

            def fake_scan(path, templates, *, threshold):
                matched = path.stem == "scene-0031"
                return MatchResult(matched, 0.0002 if matched else 0.2, 6, 0.24, 0, 20)

            def fake_evidence(path, frame_index, output_path):
                evidence_calls.append((path.stem, frame_index, output_path.name))
                return output_path

            summary = run_scan(
                clips,
                [template_path],
                output,
                threshold=0.001,
                workers=2,
                template_loader=lambda _: [object()],
                scan_function=fake_scan,
                evidence_writer=fake_evidence,
            )

            with (output / "replay_labels.csv").open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
        self.assertEqual(summary["scenes"], 2)
        self.assertEqual(summary["replay_hits"], 1)
        self.assertEqual(rows[1]["scene"], "scene-0031")
        self.assertEqual(rows[1]["label_namespace"], "auxiliary")
        self.assertEqual(rows[1]["auxiliary_labels"], "replay")
        self.assertEqual(evidence_calls, [("scene-0031", 6, "scene-0031-frame-000006.jpg")])


if __name__ == "__main__":
    unittest.main()
