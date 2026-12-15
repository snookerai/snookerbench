#!/usr/bin/env python3
"""Resumable scene detection and splitting for long snooker broadcasts."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Scene:
    number: int
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


def executable(name: str, fallback: Path | None = None) -> str:
    found = shutil.which(name)
    if found:
        return found
    if fallback and fallback.is_file():
        return str(fallback)
    raise FileNotFoundError(f"required executable not found: {name}")


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def detect(input_path: Path, output: Path, force: bool) -> Path:
    scenes = output / "scenes.csv"
    stats = output / "stats.csv"
    if scenes.is_file() and scenes.stat().st_size > 0 and not force:
        print(f"Detection already complete, reusing: {scenes}")
        return scenes

    detector = executable(
        "scenedetect", Path.home() / ".local" / "bin" / "scenedetect"
    )
    scenes_partial = output / "scenes.partial.csv"
    stats_partial = output / "stats.partial.csv"
    for partial in (scenes_partial, stats_partial):
        partial.unlink(missing_ok=True)

    command = [
        detector,
        "-q",
        "-i",
        str(input_path),
        "-d",
        "2",
        "-s",
        str(stats_partial),
        "detect-adaptive",
        "--threshold",
        "2.0",
        "--min-content-val",
        "10.0",
        "--min-scene-len",
        "2s",
        "list-scenes",
        "-o",
        str(output),
        "-f",
        scenes_partial.name,
    ]
    print("Detecting transitions with adaptive threshold=2.0, min-content=10.0...")
    subprocess.run(command, check=True)
    if not scenes_partial.is_file() or scenes_partial.stat().st_size == 0:
        raise RuntimeError("scene detection finished without producing a scene list")
    os.replace(scenes_partial, scenes)
    if stats_partial.is_file():
        os.replace(stats_partial, stats)
    atomic_json(
        output / "settings.json",
        {
            "input": str(input_path),
            "detector": "adaptive",
            "adaptive_threshold": 2.0,
            "min_content_val": 10.0,
            "min_scene_len_seconds": 2.0,
            "downscale": 2,
            "generated_at_unix": time.time(),
        },
    )
    return scenes


def read_scenes(path: Path) -> list[Scene]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    if len(rows) < 3:
        raise ValueError(f"invalid scene list: {path}")
    header = rows[1]
    number = header.index("Scene Number")
    start = header.index("Start Time (seconds)")
    end = header.index("End Time (seconds)")
    return [
        Scene(int(row[number]), float(row[start]), float(row[end]))
        for row in rows[2:]
        if row and float(row[end]) > float(row[start])
    ]


def media_duration(path: Path, ffprobe: str) -> float | None:
    if not path.is_file() or path.stat().st_size == 0:
        return None
    result = subprocess.run(
        [
            ffprobe,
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
        check=False,
    )
    try:
        return float(result.stdout.strip()) if result.returncode == 0 else None
    except ValueError:
        return None


def split_one(
    scene: Scene,
    input_path: Path,
    clips: Path,
    ffmpeg: str,
    ffprobe: str,
    split_mode: str,
) -> tuple[int, str]:
    destination = clips / f"scene-{scene.number:04d}.mkv"
    tolerance = 3.0 if split_mode == "copy" else 0.35
    existing_duration = media_duration(destination, ffprobe)
    if existing_duration is not None and abs(existing_duration - scene.duration) <= tolerance:
        return scene.number, "skipped"

    temporary = clips / f".scene-{scene.number:04d}.partial.mkv"
    temporary.unlink(missing_ok=True)
    map_args = ["-map", "0"]
    codec_args = ["-c", "copy"]
    timestamp_args = ["-avoid_negative_ts", "make_zero"]
    if split_mode == "accurate":
        map_args = ["-map", "0:v:0", "-map", "0:a?"]
        codec_args = [
            "-c:v",
            "h264_nvenc",
            "-preset",
            "p4",
            "-cq",
            "21",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
        ]
        timestamp_args = []
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{scene.start:.3f}",
        "-i",
        str(input_path),
        "-t",
        f"{scene.duration:.3f}",
        *map_args,
        *codec_args,
        *timestamp_args,
        str(temporary),
    ]
    last_error = ""
    for attempt in range(1, 4):
        result = subprocess.run(command, text=True, capture_output=True, check=False)
        duration = media_duration(temporary, ffprobe)
        if (
            result.returncode == 0
            and duration is not None
            and duration > 0
            and abs(duration - scene.duration) <= tolerance
        ):
            os.replace(temporary, destination)
            return scene.number, "created"
        last_error = result.stderr.strip()
        temporary.unlink(missing_ok=True)
        if attempt < 3:
            time.sleep(attempt)
    raise RuntimeError(f"scene {scene.number} failed after 3 attempts: {last_error}")


def split_video(
    input_path: Path,
    output: Path,
    scenes: list[Scene],
    workers: int,
    split_mode: str,
) -> None:
    ffmpeg = executable("ffmpeg")
    ffprobe = executable("ffprobe")
    clips = output / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    status_path = output / "status.json"
    counts = {"created": 0, "skipped": 0, "failed": 0}
    atomic_json(status_path, {"phase": "splitting", "total": len(scenes), **counts})

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(
                split_one,
                scene,
                input_path,
                clips,
                ffmpeg,
                ffprobe,
                split_mode,
            ): scene
            for scene in scenes
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            scene = futures[future]
            try:
                _, outcome = future.result()
                counts[outcome] += 1
            except Exception as error:  # Continue so a rerun can retry only failures.
                counts["failed"] += 1
                print(f"ERROR: {error}", file=sys.stderr)
            atomic_json(
                status_path,
                {
                    "phase": "splitting",
                    "completed": completed,
                    "total": len(scenes),
                    "last_scene": scene.number,
                    **counts,
                },
            )
    atomic_json(status_path, {"phase": "complete", "total": len(scenes), **counts})
    if counts["failed"]:
        raise RuntimeError(f"{counts['failed']} clips failed; rerun to retry them")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--detect-only", action="store_true")
    parser.add_argument("--force-detect", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--split-mode", choices=("copy", "accurate"), default="accurate"
    )
    args = parser.parse_args()

    input_path = args.input.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if args.workers < 1 or args.workers > 8:
        raise ValueError("--workers must be between 1 and 8")
    output.mkdir(parents=True, exist_ok=True)

    scene_csv = detect(input_path, output, args.force_detect)
    scenes = read_scenes(scene_csv)
    print(f"Detected {len(scenes)} scenes: {scene_csv}")
    if not args.detect_only:
        split_video(input_path, output, scenes, args.workers, args.split_mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
