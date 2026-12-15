import json
import tempfile
import unittest
from pathlib import Path

from snookerbench.download.inventory import (
    deduplicate,
    is_main_draw_session,
    load_api_records,
    normalize_record,
)


def record(video_id="video-1", title="Player A vs Player B - 2026 Round 1 (Session 1)"):
    return {
        "id": video_id,
        "attributes": {
            "_source": {
                "videoID": video_id,
                "title": title,
                "publicationData": {"startAt": "2026-04-18T10:00:00Z"},
                "accessData": {"entitlements": ["WST-PLAY-PAID-MEMBER"]},
                "assetData": {
                    "duration": 3600.5,
                    "playbackIds": [{"id": "playback-1", "policy": "signed"}],
                    "tracks": [
                        {"id": "audio-1", "type": "audio"},
                        {
                            "id": "text-1",
                            "type": "text",
                            "name": "English (auto generated)",
                            "languageCode": "en",
                            "textType": "subtitles",
                            "textSource": "generated_vod",
                            "status": "ready",
                        },
                    ],
                },
            }
        },
    }


class InventoryTests(unittest.TestCase):
    def test_normalizes_wst_record(self):
        item = normalize_record(record())
        self.assertEqual(item.video_id, "video-1")
        self.assertEqual(item.playback_id, "playback-1")
        self.assertEqual(item.duration, 3600.5)
        self.assertTrue(item.requires_membership)
        self.assertEqual(item.text_tracks[0].language_code, "en")
        self.assertEqual(item.page_url, "https://www.wst.tv/videos/video-1")

    def test_loads_data_array_and_deduplicates_by_video_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "api.json"
            path.write_text(json.dumps({"data": [record(), record()]}))
            records = load_api_records([path])
        self.assertEqual(len(deduplicate(map(normalize_record, records))), 1)

    def test_selects_only_main_draw_sessions(self):
        self.assertTrue(is_main_draw_session(normalize_record(record())))
        interview = normalize_record(record("v2", "WINNING INTERVIEW - Player A - 2026 World Championship"))
        qualifier = normalize_record(record("v3", "Player A vs Player B - 2026 Qualifying Round 4 (Session 1)"))
        self.assertFalse(is_main_draw_session(interview))
        self.assertFalse(is_main_draw_session(qualifier))


if __name__ == "__main__":
    unittest.main()
