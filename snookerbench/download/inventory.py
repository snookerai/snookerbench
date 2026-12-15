import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .models import TextTrack, VideoItem


MAIN_DRAW = re.compile(
    r"2026\s+(?:Round\s+[12]|Quarter[- ]Final|Semi[- ]Final|Final)\s*\(Session\s+\d+\)",
    re.IGNORECASE,
)


def load_api_records(paths: Iterable[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in paths:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(payload, list):
            records.extend(payload)
        elif isinstance(payload, dict):
            for key in ("data", "results", "items"):
                value = payload.get(key)
                if isinstance(value, list):
                    records.extend(value)
                    break
            else:
                raise ValueError(f"No video array in {path}")
        else:
            raise ValueError(f"Unsupported API payload in {path}")
    return records


def normalize_record(record: dict[str, Any]) -> VideoItem:
    source = record.get("attributes", {}).get("_source", record)
    asset = source.get("assetData", {})
    playback = next(
        (entry.get("id") for entry in asset.get("playbackIds", []) if entry.get("id")),
        "",
    )
    tracks = tuple(
        TextTrack(
            track_id=str(track.get("id", "")),
            name=str(track.get("name", "")),
            language_code=str(track.get("languageCode", "")),
            text_type=str(track.get("textType", "")),
            text_source=str(track.get("textSource", "")),
            status=str(track.get("status", "")),
        )
        for track in asset.get("tracks", [])
        if track.get("type") == "text"
    )
    video_id = str(source.get("videoID") or record.get("id") or source.get("id") or "")
    if not video_id or not playback:
        raise ValueError("WST record is missing video or playback ID")
    entitlements = source.get("accessData", {}).get("entitlements", [])
    return VideoItem(
        video_id=video_id,
        title=str(source.get("title") or video_id),
        page_url=f"https://www.wst.tv/videos/{video_id}",
        published_at=source.get("publicationData", {}).get("startAt"),
        duration=float(asset.get("duration") or 0),
        playback_id=str(playback),
        requires_membership="WST-PLAY-PAID-MEMBER" in entitlements,
        text_tracks=tracks,
    )


def deduplicate(items: Iterable[VideoItem]) -> list[VideoItem]:
    by_id: dict[str, VideoItem] = {}
    for item in items:
        by_id[item.video_id] = item
    return list(by_id.values())


def is_main_draw_session(item: VideoItem) -> bool:
    return "Qualifying" not in item.title and bool(MAIN_DRAW.search(item.title))
