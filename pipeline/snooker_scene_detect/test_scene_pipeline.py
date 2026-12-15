#!/usr/bin/env python3
"""Integration regression test for the snooker scene-detection pipeline."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import tempfile
from pathlib import Path


def read_cut_times(scene_csv: Path) -> list[float]:
    with scene_csv.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    if len(rows) < 3:
        return []
    header = rows[1]
    start_seconds = header.index("Start Time (seconds)")
    return [float(row[start_seconds]) for row in rows[2:] if int(row[0]) > 1]


def has_cut_near(cuts: list[float], target: float, tolerance: float) -> bool:
    return any(abs(cut - target) <= tolerance for cut in cuts)


def media_duration(path: Path) -> float:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    return float(result.stdout.strip())


def read_scene_durations(scene_csv: Path) -> list[float]:
    with scene_csv.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    header = rows[1]
    duration = header.index("Length (seconds)")
    return [float(row[duration]) for row in rows[2:]]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument(
        "--pipeline",
        type=Path,
        default=Path(__file__).with_name("scene_pipeline.py"),
    )
    parser.add_argument(
        "--make-subtitled-fixture",
        action="store_true",
        help="Extract the first 55.76 seconds with every stream before testing.",
    )
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="snooker-scene-test-") as tmp:
        output = Path(tmp)
        test_input = args.input
        if args.make_subtitled_fixture:
            test_input = output / "subtitled-fixture.mkv"
            subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(args.input),
                    "-t",
                    "55.76",
                    "-map",
                    "0",
                    "-c",
                    "copy",
                    str(test_input),
                ],
                check=True,
            )
        result = subprocess.run(
            [
                sys.executable,
                str(args.pipeline),
                "--input",
                str(test_input),
                "--output",
                str(output),
                "--force-detect",
            ],
            text=True,
            capture_output=True,
            check=False,
        )
        if result.returncode != 0:
            print(result.stdout)
            print(result.stderr, file=sys.stderr)
            raise AssertionError(f"pipeline failed with exit code {result.returncode}")

        cuts = read_cut_times(output / "scenes.csv")
        assert has_cut_near(cuts, 18.0, 0.8), f"missing cut near 18s: {cuts}"
        assert has_cut_near(cuts, 39.0, 0.8), f"missing cut near 39s: {cuts}"
        assert len(cuts) <= 3, f"too many cuts in the 55.76s regression clip: {cuts}"
        expected_durations = read_scene_durations(output / "scenes.csv")
        clips = sorted((output / "clips").glob("scene-*.mkv"))
        actual_durations = [media_duration(clip) for clip in clips]
        assert len(clips) == len(expected_durations)
        for expected, actual in zip(expected_durations, actual_durations):
            assert abs(expected - actual) <= 0.5, (
                f"imprecise split: expected {expected:.3f}s, got {actual:.3f}s"
            )
        print(
            f"PASS: expected cuts {cuts}; precise clip durations {actual_durations}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
