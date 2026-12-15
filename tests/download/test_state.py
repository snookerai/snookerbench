import tempfile
import unittest
from pathlib import Path

from snookerbench.download.models import TextTrack, VideoItem
from snookerbench.download.state import TaskStore


def item(title="Match Session 1", text_tracks=()):
    return VideoItem(
        video_id="video-1",
        title=title,
        page_url="https://www.wst.tv/videos/video-1",
        published_at="2026-04-18T10:00:00Z",
        duration=100.0,
        playback_id="playback-1",
        requires_membership=True,
        text_tracks=text_tracks,
    )


class StateTests(unittest.TestCase):
    def test_upsert_preserves_task_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = TaskStore(Path(tmp) / "state.sqlite3")
            store.upsert(item())
            store.update("video-1", status="DOWNLOADING", output_path="file.mp4", last_error="network")
            store.upsert(item("Renamed Match Session 1"))
            row = store.get("video-1")
            self.assertEqual(row["title"], "Renamed Match Session 1")
            self.assertEqual(row["status"], "DOWNLOADING")
            self.assertEqual(row["output_path"], "file.mp4")
            self.assertEqual(row["last_error"], "network")

    def test_rejects_unknown_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = TaskStore(Path(tmp) / "state.sqlite3")
            store.upsert(item())
            with self.assertRaisesRegex(ValueError, "Unknown status"):
                store.update("video-1", status="MAGIC")

    def test_persists_text_track_metadata(self):
        subtitle = TextTrack("text-1", "English", "en", "subtitles", "generated_vod", "ready")
        with tempfile.TemporaryDirectory() as tmp:
            store = TaskStore(Path(tmp) / "state.sqlite3")
            store.upsert(item(text_tracks=(subtitle,)))
            restored = store.video_item("video-1")
            self.assertEqual(restored.text_tracks, (subtitle,))


if __name__ == "__main__":
    unittest.main()
