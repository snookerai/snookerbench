import os
import subprocess
from pathlib import Path
from typing import Iterable

from .video_probe import probe_duration


def sample_times(
    duration: float, ratios: Iterable[float] = (0.2, 0.5, 0.8), edge_margin: float = 0.25
) -> tuple[float, ...]:
    if duration <= 0:
        raise ValueError("duration must be positive")
    if edge_margin < 0:
        raise ValueError("edge_margin cannot be negative")
    usable_margin = min(edge_margin, duration / 2)
    times = []
    for ratio in ratios:
        if not 0 <= ratio <= 1:
            raise ValueError(f"ratio must be between 0 and 1: {ratio}")
        times.append(round(min(max(duration * ratio, usable_margin), duration - usable_margin), 6))
    return tuple(times)


def extract_frame(
    video_path: str | Path,
    output_path: str | Path,
    timestamp: float,
    *,
    width: int = 640,
    ffmpeg: str = "ffmpeg",
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = output_path.with_name(f"{output_path.stem}.partial{output_path.suffix}")
    try:
        subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                f"{timestamp:.6f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-vf",
                f"scale={width}:-2",
                "-q:v",
                "2",
                str(partial_path),
            ],
            check=True,
        )
        if not partial_path.is_file() or partial_path.stat().st_size == 0:
            raise RuntimeError(f"ffmpeg produced an empty frame: {partial_path}")
        os.replace(partial_path, output_path)
    finally:
        partial_path.unlink(missing_ok=True)


def extract_video(
    video_path: str | Path,
    output_root: str | Path,
    *,
    ratios: Iterable[float] = (0.2, 0.5, 0.8),
    edge_margin: float = 0.25,
    width: int = 640,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
) -> list[dict[str, object]]:
    video_path = Path(video_path)
    output_dir = Path(output_root) / video_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)
    duration = probe_duration(video_path, ffprobe=ffprobe)
    ratio_values = tuple(ratios)
    times = sample_times(duration, ratio_values, edge_margin)
    rows = []
    for index, (ratio, timestamp) in enumerate(zip(ratio_values, times), start=1):
        output_path = output_dir / f"frame-{index:02d}-r{int(round(ratio * 100)):02d}.jpg"
        status = "skipped" if output_path.is_file() and output_path.stat().st_size > 0 else "created"
        error = ""
        if status == "created":
            try:
                extract_frame(video_path, output_path, timestamp, width=width, ffmpeg=ffmpeg)
            except Exception as exc:
                status = "failed"
                error = str(exc)
        rows.append(
            {
                "scene": video_path.stem,
                "video_path": str(video_path.resolve()),
                "frame_path": str(output_path.resolve()),
                "ratio": ratio,
                "timestamp": timestamp,
                "duration": duration,
                "status": status,
                "error": error,
            }
        )
    return rows
