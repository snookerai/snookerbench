import re
import subprocess
import urllib.request
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit, urlunsplit

from .models import TextTrack


class SubtitleError(ValueError):
    pass


def select_official_english_track(tracks: tuple[TextTrack, ...]) -> TextTrack | None:
    for track in tracks:
        if (
            track.status.lower() == "ready"
            and track.language_code.lower().startswith("en")
            and track.text_type.lower() in {"subtitles", "captions"}
            and "storyboard" not in f"{track.name} {track.text_source}".lower()
        ):
            return track
    return None


def build_official_vtt_url(master_url: str, playback_id: str, track_id: str) -> str:
    parsed = urlsplit(master_url)
    token = parse_qs(parsed.query).get("token", [""])[0]
    if not token:
        raise SubtitleError("Signed master URL has no token")
    return urlunsplit(
        ("https", "stream.mux.com", f"/{playback_id}/text/{track_id}.vtt", urlencode({"token": token}), "")
    )


def download_official_vtt(url: str, output_path: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        data = response.read()
    if not data.lstrip().startswith(b"WEBVTT"):
        raise SubtitleError("Official subtitle response is not WebVTT")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(data)


def extract_audio(video_path: Path, audio_path: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            "-y",
            str(audio_path),
        ],
        check=True,
    )


def build_whisper_command(
    audio_path: Path,
    output_dir: Path,
    model: str = "base.en",
    model_dir: Path = Path("models/whisper"),
    device: str = "cpu",
    output_format: str = "all",
) -> list[str]:
    return [
        "whisper",
        str(audio_path),
        "--model",
        model,
        "--model_dir",
        str(model_dir),
        "--device",
        device,
        "--language",
        "en",
        "--task",
        "transcribe",
        "--output_dir",
        str(output_dir),
        "--output_format",
        output_format,
        "--fp16",
        "False",
        "--verbose",
        "False",
    ]


SRT_CUE = re.compile(r"\d{2}:\d{2}:\d{2},\d{3}\s+-->\s+\d{2}:\d{2}:\d{2},\d{3}")


def validate_srt(path: Path) -> None:
    if not path.exists() or path.stat().st_size == 0:
        raise SubtitleError("SRT file is missing or empty")
    content = path.read_text(encoding="utf-8", errors="replace")
    if not SRT_CUE.search(content):
        raise SubtitleError("SRT file has no timed cues")
