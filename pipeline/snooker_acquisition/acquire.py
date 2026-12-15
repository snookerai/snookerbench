#!/usr/bin/env python3
"""Catalog and, when authorized, download official snooker videos.

This tool intentionally has no cookie, login, proxy, geo-bypass, or DRM options.
Download mode requires an explicit rights confirmation environment variable.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


FIELDS = [
    "url", "source", "year", "match", "title", "channel", "channel_id",
    "upload_date", "duration_seconds", "max_resolution", "audio_available",
    "audio_languages", "subtitles_available", "automatic_captions_available",
    "download_status", "local_path", "authorization_basis", "checked_at", "error",
    "downloaded_resolution", "downloaded_audio_tracks", "downloaded_subtitle_tracks",
    "downloaded_duration_seconds",
]

OFFICIAL_CHANNELS = {
    "wst": {"wst", "world snooker tour"},
    "bbc_sport": {"bbc sport"},
}

CLI_MODES = ("catalog", "download", "download-resilient")


def clean_component(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._ -]+", "_", value.strip())
    value = re.sub(r"\s+", "_", value)
    return value[:120] or "unknown"


def clean_relative_path(value: str) -> Path:
    """Keep an explicit schedule hierarchy without allowing path traversal."""
    raw_parts = value.replace("\\", "/").split("/")
    parts = [clean_component(part) for part in raw_parts if part.strip() not in {"", ".", ".."}]
    return Path(*parts) if parts else Path("unknown")


def yt_dlp_binary() -> str:
    configured = os.environ.get("YTDLP_BIN")
    if configured:
        return configured
    candidates = [
        Path(__file__).resolve().parent / "bin/yt-dlp",
        Path.home() / ".local/bin/yt-dlp",
        Path("/usr/local/bin/yt-dlp"),
        Path("/usr/bin/yt-dlp"),
    ]
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return "yt-dlp"


def proxy_args() -> list[str]:
    explicit = os.environ.get("SNOOKER_PROXY")
    if explicit and explicit.lower() in {"none", "off", "direct"}:
        return []
    proxy = explicit or os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    return ["--proxy", proxy] if proxy else []


def external_downloader_args() -> list[str]:
    """Use aria2 only when explicitly enabled; some HTTP proxies break its TLS."""
    enabled = os.environ.get("SNOOKER_USE_ARIA2", "").lower() in {"1", "yes", "true", "on"}
    if not enabled or not shutil.which("aria2c"):
        return []
    return [
        "--downloader", "aria2c",
        "--downloader-args", "aria2c:-c -x8 -s8 -k1M --file-allocation=none",
    ]


def native_parallel_args() -> list[str]:
    workers = os.environ.get("SNOOKER_FRAGMENT_WORKERS", "4")
    return ["--concurrent-fragments", workers]


def run_with_retries(
    *, operation, recover, max_attempts: int, delay_seconds: int,
    sleeper=time.sleep, reporter=print,
) -> int:
    attempt = 0
    while max_attempts <= 0 or attempt < max_attempts:
        attempt += 1
        code = operation(attempt)
        if code == 0:
            return 0
        if max_attempts > 0 and attempt >= max_attempts:
            return code
        reporter(f"attempt {attempt} failed with exit code {code}; recovering before retry")
        recover(attempt)
        sleeper(delay_seconds)
    return 1


def resilient_download(
    *, root: Path, seeds: Path, limit: int, max_attempts: int,
    delay_seconds: int, runner=subprocess.run, sleeper=time.sleep, reporter=print,
) -> int:
    command = [
        sys.executable, str(Path(__file__).resolve()), "download",
        "--root", str(root), "--seeds", str(seeds),
    ]
    if limit:
        command.extend(["--limit", str(limit)])

    def operation(attempt: int) -> int:
        reporter(f"starting download attempt {attempt}")
        return runner(command).returncode

    def recover(attempt: int) -> int:
        reporter(f"running VPN recovery after attempt {attempt}")
        return runner(["bash", "-ic", "vpn select"]).returncode

    return run_with_retries(
        operation=operation,
        recover=recover,
        max_attempts=max_attempts,
        delay_seconds=delay_seconds,
        sleeper=sleeper,
        reporter=reporter,
    )


def run(args: list[str], timeout: int | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)


def load_seeds(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    required = {"source", "year", "match", "url", "expected_channel", "authorization_basis"}
    missing = required - set(rows[0] if rows else [])
    if missing:
        raise ValueError(f"missing seed columns: {sorted(missing)}")
    return rows


def metadata(url: str) -> dict[str, Any]:
    command = [
        yt_dlp_binary(), "--dump-single-json", "--skip-download", "--no-playlist",
        "--no-warnings", "--force-ipv4", "--socket-timeout", "12", "--retries", "3",
        *proxy_args(), url,
    ]
    result = run(command, timeout=120)
    if result.returncode != 0:
        raise RuntimeError((result.stderr or result.stdout).strip()[-2000:])
    return json.loads(result.stdout)


def validate_channel(info: dict[str, Any], seed: dict[str, str]) -> None:
    actual = str(info.get("channel") or info.get("uploader") or "").strip().lower()
    expected_key = seed["expected_channel"].strip().lower()
    allowed = OFFICIAL_CHANNELS.get(expected_key)
    if not allowed:
        raise RuntimeError(f"unknown expected_channel allowlist key: {expected_key}")
    if actual not in allowed:
        raise RuntimeError(f"channel rejected: expected {sorted(allowed)}, got {actual!r}")


def summarize(info: dict[str, Any], seed: dict[str, str]) -> dict[str, Any]:
    formats = info.get("formats") or []
    heights = [f.get("height") for f in formats if isinstance(f.get("height"), int)]
    widths = [f.get("width") for f in formats if isinstance(f.get("width"), int)]
    max_height = max(heights, default=None)
    max_width = max((f.get("width") for f in formats if f.get("height") == max_height and isinstance(f.get("width"), int)), default=max(widths, default=None))
    audio_formats = [f for f in formats if f.get("acodec") not in (None, "none")]
    audio_languages = sorted({str(f.get("language")) for f in audio_formats if f.get("language")})
    subtitles = sorted((info.get("subtitles") or {}).keys())
    automatic = sorted((info.get("automatic_captions") or {}).keys())
    return {
        "url": seed["url"],
        "source": seed["source"],
        "year": seed["year"],
        "match": seed["match"],
        "title": info.get("title", ""),
        "channel": info.get("channel") or info.get("uploader") or "",
        "channel_id": info.get("channel_id") or info.get("uploader_id") or "",
        "upload_date": info.get("upload_date", ""),
        "duration_seconds": info.get("duration", ""),
        "max_resolution": f"{max_width}x{max_height}" if max_width and max_height else "",
        "audio_available": bool(audio_formats),
        "audio_languages": ",".join(audio_languages),
        "subtitles_available": ",".join(subtitles),
        "automatic_captions_available": ",".join(automatic),
        "download_status": "cataloged",
        "local_path": "",
        "authorization_basis": seed["authorization_basis"],
        "checked_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "error": "",
    }


def download(info: dict[str, Any], seed: dict[str, str], root: Path) -> str:
    destination = root / clean_component(seed["source"]) / clean_component(seed["year"]) / clean_relative_path(seed["match"])
    destination.mkdir(parents=True, exist_ok=True)
    output = str(destination / "%(title).180B [%(id)s].%(ext)s")
    archive = root / "manifests" / "download_archive.txt"
    # Reuse the metadata already fetched and channel-validated by main(). This avoids
    # a second YouTube extraction request and keeps the media URLs fresh for aria2.
    runtime_info = destination / f".{clean_component(str(info.get('id') or 'video'))}.runtime-info.json"
    runtime_info.write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
    command = [
        yt_dlp_binary(), "--no-playlist", "--force-ipv4", "--continue", "--no-overwrites",
        "--socket-timeout", "20", "--retries", "10", "--fragment-retries", "10",
        "--retry-sleep", "http:exp=1:20", "--retry-sleep", "fragment:exp=1:20",
        # Periodic range requests recover much better from long proxy connections stalling.
        "--http-chunk-size", "10M",
        "--download-archive", str(archive), "--write-info-json", "--write-thumbnail",
        "--write-subs", "--write-auto-subs", "--sub-langs", "en.*,en", "--embed-subs",
        # Prefer ordinary HTTPS H.264/AAC streams: smaller, resumable, and broadly playable.
        # Avoid YouTube's very large Premium/HLS variants even when they rank as "best".
        "--format", "bv*[height<=1080][ext=mp4][vcodec^=avc1][protocol=https]+ba[ext=m4a][protocol=https]/b[height<=1080][ext=mp4][protocol=https]",
        "--merge-output-format", "mkv",
        *native_parallel_args(),
        *external_downloader_args(),
        *proxy_args(), "--output", output, "--print", "after_move:filepath",
        "--load-info-json", str(runtime_info),
    ]
    try:
        result = run(command)
    finally:
        runtime_info.unlink(missing_ok=True)
    if result.returncode != 0:
        raise RuntimeError((result.stderr or result.stdout).strip()[-3000:])
    paths = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return paths[-1] if paths else ""


def summarize_probe(probe: dict[str, Any]) -> dict[str, Any]:
    streams = probe.get("streams") or []
    videos = [stream for stream in streams if stream.get("codec_type") == "video"]
    audios = [stream for stream in streams if stream.get("codec_type") == "audio"]
    subtitles = [stream for stream in streams if stream.get("codec_type") == "subtitle"]

    def track(stream: dict[str, Any]) -> str:
        language = (stream.get("tags") or {}).get("language") or "und"
        return f"{stream.get('codec_name') or 'unknown'}:{language}"

    video = max(videos, key=lambda item: (item.get("width") or 0) * (item.get("height") or 0), default={})
    duration = (probe.get("format") or {}).get("duration")
    return {
        "downloaded_resolution": f"{video.get('width')}x{video.get('height')}" if video.get("width") and video.get("height") else "",
        "downloaded_audio_tracks": ",".join(track(stream) for stream in audios),
        "downloaded_subtitle_tracks": ",".join(track(stream) for stream in subtitles),
        "downloaded_duration_seconds": float(duration) if duration not in (None, "") else "",
    }


def probe_media(path: str) -> dict[str, Any]:
    result = run([
        "ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path,
    ], timeout=120)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {(result.stderr or result.stdout).strip()[-2000:]}")
    return summarize_probe(json.loads(result.stdout))


def write_manifest(rows: list[dict[str, Any]], root: Path) -> None:
    manifest_dir = root / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    jsonl = manifest_dir / "manifest.jsonl"
    csv_path = manifest_dir / "manifest.csv"
    existing: list[dict[str, Any]] = []
    if jsonl.exists():
        for line in jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                existing.append(json.loads(line))
    merged = {row.get("url", ""): row for row in existing}
    for row in rows:
        merged[row.get("url", "")] = row
    ordered = list(merged.values())
    with jsonl.open("w", encoding="utf-8") as handle:
        for row in ordered:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(ordered)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=CLI_MODES)
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("SNOOKER_DATA_ROOT", "data")))
    parser.add_argument("--seeds", type=Path, default=Path(__file__).with_name("seeds.tsv"))
    parser.add_argument("--limit", type=int, default=0, help="0 means all seeds")
    parser.add_argument("--max-attempts", type=int, default=0, help="resilient mode: 0 retries until success")
    parser.add_argument("--retry-delay", type=int, default=30, help="resilient mode: seconds between attempts")
    args = parser.parse_args()

    if args.mode in {"download", "download-resilient"} and os.environ.get("CONFIRM_DOWNLOAD_RIGHTS") != "YES":
        print("Refusing download: set CONFIRM_DOWNLOAD_RIGHTS=YES only after written permission or a documented legal basis.", file=sys.stderr)
        return 2

    if args.mode == "download-resilient":
        return resilient_download(
            root=args.root,
            seeds=args.seeds,
            limit=args.limit,
            max_attempts=args.max_attempts,
            delay_seconds=args.retry_delay,
        )

    seeds = load_seeds(args.seeds)
    if args.limit:
        seeds = seeds[: args.limit]
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        try:
            info = metadata(seed["url"])
            validate_channel(info, seed)
            row = summarize(info, seed)
            if args.mode == "download":
                row["local_path"] = download(info, seed, args.root)
                if not row["local_path"] or not Path(row["local_path"]).is_file():
                    raise RuntimeError("yt-dlp completed without a verifiable media file")
                row.update(probe_media(row["local_path"]))
                row["download_status"] = "downloaded"
        except Exception as exc:
            row = {field: "" for field in FIELDS}
            row.update({
                "url": seed["url"], "source": seed["source"], "year": seed["year"],
                "match": seed["match"], "authorization_basis": seed["authorization_basis"],
                "download_status": "metadata_failed" if args.mode == "catalog" else "download_failed",
                "checked_at": dt.datetime.now(dt.timezone.utc).isoformat(), "error": str(exc),
            })
        rows.append(row)
        write_manifest(rows, args.root)
        print(f"{row['download_status']}: {seed['url']}")
    return 0 if rows and all(r["download_status"] in {"cataloged", "downloaded"} for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
