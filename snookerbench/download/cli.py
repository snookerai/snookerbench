import argparse
import json
import re
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from .inventory import deduplicate, is_main_draw_session, load_api_records, normalize_record
from .manifest import ManifestError, validate_manifest_url
from .media import (
    MediaVerificationError,
    build_ytdlp_command,
    extract_review_frame,
    probe_file,
    sanitize_filename,
    sha256_file,
    verify_probe,
)
from .state import TaskStore
from .subtitles import (
    build_official_vtt_url,
    build_whisper_command,
    download_official_vtt,
    extract_audio,
    select_official_english_track,
    validate_srt,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download authorized WST videos safely")
    commands = parser.add_subparsers(dest="command", required=True)

    inventory = commands.add_parser("inventory", help="import saved WST API JSON")
    inventory.add_argument("files", nargs="+", type=Path)
    inventory.add_argument("--db", type=Path, default=Path("state/wst.sqlite3"))
    inventory.add_argument("--export", type=Path, default=Path("data/2026-world-championship.json"))
    inventory.add_argument("--scope", choices=("main-draw", "all"), default="main-draw")

    status = commands.add_parser("status", help="show resumable task state")
    status.add_argument("--db", type=Path, default=Path("state/wst.sqlite3"))
    status.add_argument("--status")

    queue = commands.add_parser("queue", help="emit machine-readable inventory state")
    queue.add_argument("--db", type=Path, default=Path("state/wst.sqlite3"))
    queue.add_argument("--format", choices=("tsv", "jsonl"), default="tsv")

    download = commands.add_parser("download", help="download and verify one inventory item")
    download.add_argument("video_id")
    download.add_argument("--manifest-file", type=Path, required=True)
    download.add_argument("--db", type=Path, default=Path("state/wst.sqlite3"))
    download.add_argument(
        "--output-root", type=Path, default=Path("origin_videos")
    )
    download.add_argument("--fragments", type=int, default=8)
    download.add_argument("--tolerance", type=float, default=5.0)
    download.add_argument("--model", default="base.en")
    download.add_argument("--model-dir", type=Path, default=Path("models/whisper"))
    download.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    download.add_argument("--no-transcribe", action="store_true")

    transcribe = commands.add_parser("transcribe", help="resume only the Whisper subtitle stage")
    transcribe.add_argument("video_id")
    transcribe.add_argument("--db", type=Path, default=Path("state/wst.sqlite3"))
    transcribe.add_argument("--model", default="base.en")
    transcribe.add_argument("--model-dir", type=Path, default=Path("models/whisper"))
    transcribe.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    return parser


def redact_text(value: str | None) -> str:
    if not value:
        return ""
    value = re.sub(r"(https://[^\s?]+)\?\S+", r"\1?<redacted>", value)
    value = re.sub(r"(?i)(token=)[^\s&]+", r"\1<redacted>", value)
    return value


def format_status_row(row: dict) -> str:
    error = redact_text(row.get("last_error"))
    suffix = f" | {error}" if error else ""
    return f"{row['video_id']} | {row['status']} | {row['title']}{suffix}"


def format_queue_row(row: dict) -> str:
    title = re.sub(r"[\t\r\n]+", " ", row["title"]).strip()
    values = (
        row["video_id"],
        title,
        f"{float(row['expected_duration']):.3f}",
        row["playback_id"],
        row["status"],
        row.get("output_path") or "-",
        row.get("subtitle_path") or "-",
    )
    return "\t".join(values)


def command_inventory(args: argparse.Namespace) -> int:
    records = load_api_records(args.files)
    items = deduplicate(map(normalize_record, records))
    if args.scope == "main-draw":
        items = [item for item in items if is_main_draw_session(item)]
    store = TaskStore(args.db)
    for item in items:
        store.upsert(item)
    args.export.parent.mkdir(parents=True, exist_ok=True)
    args.export.write_text(
        json.dumps([asdict(item) for item in items], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    member_count = sum(item.requires_membership for item in items)
    official_count = sum(bool(select_official_english_track(item.text_tracks)) for item in items)
    print(
        f"Imported {len(items)} {args.scope} items; "
        f"member={member_count}; official_subtitles={official_count}"
    )
    return 0


def command_status(args: argparse.Namespace) -> int:
    store = TaskStore(args.db)
    for row in store.list(args.status):
        print(format_status_row(row))
    return 0


def command_queue(args: argparse.Namespace) -> int:
    store = TaskStore(args.db)
    for row in store.list():
        if args.format == "tsv":
            print(format_queue_row(row))
        else:
            safe = {
                key: row.get(key)
                for key in (
                    "video_id",
                    "title",
                    "expected_duration",
                    "playback_id",
                    "status",
                    "output_path",
                    "subtitle_path",
                )
            }
            print(json.dumps(safe, ensure_ascii=False))
    return 0


def _fail(store: TaskStore, video_id: str, status: str, message: str) -> int:
    store.update(video_id, status=status, last_error=redact_text(message))
    print(f"{status}: {redact_text(message)}", file=sys.stderr)
    return 1


def command_download(args: argparse.Namespace) -> int:
    store = TaskStore(args.db)
    item = store.video_item(args.video_id)
    manifest_url = args.manifest_file.read_text(encoding="utf-8").strip()
    args.manifest_file.unlink(missing_ok=True)
    try:
        validate_manifest_url(manifest_url, item.playback_id)
    except ManifestError as error:
        return _fail(store, item.video_id, "NEEDS_TOKEN", str(error))

    video_dir = args.output_root / f"{sanitize_filename(item.title)} [{item.video_id}]"
    video_dir.mkdir(parents=True, exist_ok=True)
    video_path = video_dir / f"{sanitize_filename(item.title)}.mp4"
    try:
        store.update(item.video_id, status="READY", last_error=None)
        manifest_probe = probe_file(manifest_url)
        verify_probe(manifest_probe, item.duration, args.tolerance)
        store.update(item.video_id, status="DOWNLOADING", output_path=str(video_path))
        subprocess.run(
            build_ytdlp_command(manifest_url, video_path, args.fragments),
            check=True,
        )
        store.update(item.video_id, status="DOWNLOADED")
        final_probe = probe_file(video_path)
        verify_probe(final_probe, item.duration, args.tolerance)
        digest = sha256_file(video_path)
        frame_path = video_dir / "review-frame.jpg"
        extract_review_frame(video_path, frame_path, final_probe.duration)
        store.update(
            item.video_id,
            status="VERIFIED",
            actual_duration=final_probe.duration,
            sha256=digest,
        )

        official = select_official_english_track(item.text_tracks)
        subtitle_path: Path | None = None
        if official is not None:
            subtitle_path = video_dir / f"{sanitize_filename(item.title)}.en.vtt"
            subtitle_url = build_official_vtt_url(manifest_url, item.playback_id, official.track_id)
            download_official_vtt(subtitle_url, subtitle_path)
        elif not args.no_transcribe:
            audio_path = video_dir / "audio.wav"
            extract_audio(video_path, audio_path)
            args.model_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                build_whisper_command(
                    audio_path, video_dir, args.model, args.model_dir, args.device
                ),
                check=True,
            )
            subtitle_path = video_dir / "audio.srt"
            validate_srt(subtitle_path)
            audio_path.unlink(missing_ok=True)

        if subtitle_path is not None:
            store.update(item.video_id, status="SUBTITLED", subtitle_path=str(subtitle_path))
            store.update(item.video_id, status="COMPLETE")
        else:
            store.update(item.video_id, status="COMPLETE")
        print(
            json.dumps(
                {
                    "video_id": item.video_id,
                    "status": "COMPLETE",
                    "video": str(video_path),
                    "duration": final_probe.duration,
                    "sha256": digest,
                    "subtitle": str(subtitle_path) if subtitle_path else None,
                    "review_frame": str(frame_path),
                },
                ensure_ascii=False,
            )
        )
        return 0
    except MediaVerificationError as error:
        return _fail(store, item.video_id, "REVIEW_REQUIRED", str(error))
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        return _fail(store, item.video_id, "FAILED", str(error))


def command_transcribe(args: argparse.Namespace) -> int:
    store = TaskStore(args.db)
    row = store.get(args.video_id)
    if not row.get("output_path"):
        return _fail(store, args.video_id, "FAILED", "Task has no downloaded video path")
    video_path = Path(row["output_path"])
    if not video_path.exists():
        return _fail(store, args.video_id, "FAILED", "Downloaded video file is missing")
    video_dir = video_path.parent
    audio_path = video_dir / "audio.wav"
    subtitle_path = video_dir / "audio.srt"
    try:
        if not audio_path.exists():
            extract_audio(video_path, audio_path)
        args.model_dir.mkdir(parents=True, exist_ok=True)
        store.update(args.video_id, status="VERIFIED", last_error=None)
        subprocess.run(
            build_whisper_command(audio_path, video_dir, args.model, args.model_dir, args.device),
            check=True,
        )
        validate_srt(subtitle_path)
        audio_path.unlink(missing_ok=True)
        store.update(args.video_id, status="SUBTITLED", subtitle_path=str(subtitle_path))
        store.update(args.video_id, status="COMPLETE")
        print(json.dumps({"video_id": args.video_id, "status": "COMPLETE", "subtitle": str(subtitle_path)}))
        return 0
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        return _fail(store, args.video_id, "FAILED", str(error))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {
        "inventory": command_inventory,
        "status": command_status,
        "queue": command_queue,
        "download": command_download,
        "transcribe": command_transcribe,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
