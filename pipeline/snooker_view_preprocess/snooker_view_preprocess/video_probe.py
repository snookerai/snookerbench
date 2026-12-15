import json
import subprocess
from pathlib import Path


def probe_duration(video_path: str | Path, ffprobe: str = "ffprobe") -> float:
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(video_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(result.stdout)
    raw_duration = payload.get("format", {}).get("duration")
    if raw_duration is None:
        raise ValueError(f"ffprobe did not report duration for {video_path}")
    duration = float(raw_duration)
    if duration <= 0:
        raise ValueError(f"invalid duration {duration} for {video_path}")
    return duration
