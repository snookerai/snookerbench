import json
import sqlite3
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .models import TextTrack, VideoItem


STATUSES = {
    "DISCOVERED",
    "NEEDS_TOKEN",
    "READY",
    "DOWNLOADING",
    "DOWNLOADED",
    "VERIFIED",
    "SUBTITLED",
    "COMPLETE",
    "REVIEW_REQUIRED",
    "FAILED",
}


class TaskStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS videos (
                video_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                page_url TEXT NOT NULL,
                published_at TEXT,
                expected_duration REAL NOT NULL,
                playback_id TEXT NOT NULL,
                requires_membership INTEGER NOT NULL,
                text_tracks_json TEXT NOT NULL DEFAULT '[]',
                status TEXT NOT NULL DEFAULT 'DISCOVERED',
                output_path TEXT,
                actual_duration REAL,
                sha256 TEXT,
                subtitle_path TEXT,
                last_error TEXT,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        columns = {row[1] for row in self.connection.execute("PRAGMA table_info(videos)")}
        if "text_tracks_json" not in columns:
            self.connection.execute(
                "ALTER TABLE videos ADD COLUMN text_tracks_json TEXT NOT NULL DEFAULT '[]'"
            )
        self.connection.commit()

    def upsert(self, item: VideoItem) -> None:
        self.connection.execute(
            """
            INSERT INTO videos (
                video_id, title, page_url, published_at, expected_duration,
                playback_id, requires_membership, text_tracks_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(video_id) DO UPDATE SET
                title=excluded.title,
                page_url=excluded.page_url,
                published_at=excluded.published_at,
                expected_duration=excluded.expected_duration,
                playback_id=excluded.playback_id,
                requires_membership=excluded.requires_membership,
                text_tracks_json=excluded.text_tracks_json,
                updated_at=CURRENT_TIMESTAMP
            """,
            (
                item.video_id,
                item.title,
                item.page_url,
                item.published_at,
                item.duration,
                item.playback_id,
                int(item.requires_membership),
                json.dumps([asdict(track) for track in item.text_tracks]),
            ),
        )
        self.connection.commit()

    def update(self, video_id: str, **values: Any) -> None:
        allowed = {"status", "output_path", "actual_duration", "sha256", "subtitle_path", "last_error"}
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"Unknown fields: {', '.join(sorted(unknown))}")
        if "status" in values and values["status"] not in STATUSES:
            raise ValueError(f"Unknown status: {values['status']}")
        if not values:
            return
        assignments = ", ".join(f"{name}=?" for name in values)
        parameters = [*values.values(), video_id]
        cursor = self.connection.execute(
            f"UPDATE videos SET {assignments}, updated_at=CURRENT_TIMESTAMP WHERE video_id=?",
            parameters,
        )
        if cursor.rowcount != 1:
            raise KeyError(video_id)
        self.connection.commit()

    def get(self, video_id: str) -> dict[str, Any]:
        row = self.connection.execute("SELECT * FROM videos WHERE video_id=?", (video_id,)).fetchone()
        if row is None:
            raise KeyError(video_id)
        return dict(row)

    def video_item(self, video_id: str) -> VideoItem:
        row = self.get(video_id)
        tracks = tuple(TextTrack(**values) for values in json.loads(row["text_tracks_json"]))
        return VideoItem(
            video_id=row["video_id"],
            title=row["title"],
            page_url=row["page_url"],
            published_at=row["published_at"],
            duration=row["expected_duration"],
            playback_id=row["playback_id"],
            requires_membership=bool(row["requires_membership"]),
            text_tracks=tracks,
        )

    def list(self, status: str | None = None) -> list[dict[str, Any]]:
        if status is not None:
            if status not in STATUSES:
                raise ValueError(f"Unknown status: {status}")
            rows = self.connection.execute(
                "SELECT * FROM videos WHERE status=? ORDER BY published_at, title", (status,)
            ).fetchall()
        else:
            rows = self.connection.execute("SELECT * FROM videos ORDER BY published_at, title").fetchall()
        return [dict(row) for row in rows]
