import hashlib
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path


class MediaVerificationError(ValueError):
    pass


@dataclass(frozen=True)
class MediaProbe:
    duration: float
    has_video: bool
    has_audio: bool
    width: int | None
    height: int | None


def sanitize_filename(title: str) -> str:
    sanitized = re.sub(r"[\\/:*?\"<>|]", "_", title)
    return sanitized.strip().rstrip(".")[:180]


def build_ytdlp_command(url: str, output_path: Path, fragments: int = 8) -> list[str]:
    return [
        "yt-dlp",
        "--quiet",
        "--progress",
        "--continue",
        "--concurrent-fragments",
        str(fragments),
        "--retries",
        "infinite",
        "--fragment-retries",
        "infinite",
        "--retry-sleep",
        "fragment:exp=1:20",
        "-f",
        "bestvideo+bestaudio/best",
        "--remux-video",
        "mp4",
        "--output",
        str(output_path),
        url,
    ]


def parse_probe(output: str) -> MediaProbe:
    payload = json.loads(output)
    streams = payload.get("streams", [])
    videos = [stream for stream in streams if stream.get("codec_type") == "video"]
    return MediaProbe(
        duration=float(payload.get("format", {}).get("duration") or 0),
        has_video=bool(videos),
        has_audio=any(stream.get("codec_type") == "audio" for stream in streams),
        width=max((int(stream.get("width") or 0) for stream in videos), default=0) or None,
        height=max((int(stream.get("height") or 0) for stream in videos), default=0) or None,
    )


def probe_file(path_or_url: str | Path) -> MediaProbe:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type,width,height",
            "-of",
            "json",
            str(path_or_url),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return parse_probe(result.stdout)


def verify_probe(probe: MediaProbe, expected_duration: float, tolerance: float = 5.0) -> None:
    if not probe.has_video:
        raise MediaVerificationError("Media has no video stream")
    if not probe.has_audio:
        raise MediaVerificationError("Media has no audio stream")
    known_wst_placeholder = abs(expected_duration - 10.080) < 0.001 and probe.duration >= 60
    if not known_wst_placeholder and abs(probe.duration - expected_duration) > tolerance:
        raise MediaVerificationError(
            f"Media duration {probe.duration:.3f}s differs from expected {expected_duration:.3f}s"
        )


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_review_frame(video_path: Path, output_path: Path, duration: float) -> None:
    timestamp = min(max(duration * 0.25, 30), max(duration - 1, 0))
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{timestamp:.3f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-y",
            str(output_path),
        ],
        check=True,
    )
