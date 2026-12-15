import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from snookerbench.download.media import (
    MediaVerificationError,
    build_ytdlp_command,
    parse_probe,
    sanitize_filename,
    sha256_file,
    verify_probe,
)


class MediaTests(unittest.TestCase):
    def test_sanitizes_filename_and_builds_resumable_command(self):
        self.assertEqual(sanitize_filename('A/B: C? "D"'), "A_B_ C_ _D_")
        command = build_ytdlp_command("SECRET_URL", Path("out.mp4"), fragments=8)
        self.assertEqual(command[0], "yt-dlp")
        self.assertIn("--continue", command)
        self.assertIn("--concurrent-fragments", command)
        self.assertEqual(command[command.index("--concurrent-fragments") + 1], "8")
        self.assertIn("--fragment-retries", command)
        self.assertIn("--quiet", command)
        self.assertIn("--progress", command)
        self.assertEqual(command[-1], "SECRET_URL")

    def test_parses_and_verifies_duration_and_streams(self):
        payload = json.dumps({
            "format": {"duration": "100.4"},
            "streams": [{"codec_type": "video", "width": 1920, "height": 1080}, {"codec_type": "audio"}],
        })
        probe = parse_probe(payload)
        self.assertEqual(probe.height, 1080)
        verify_probe(probe, expected_duration=100, tolerance=1)
        with self.assertRaisesRegex(MediaVerificationError, "duration"):
            verify_probe(probe, expected_duration=90, tolerance=1)

    def test_requires_video_and_audio_and_hashes_incrementally(self):
        payload = json.dumps({"format": {"duration": "10"}, "streams": [{"codec_type": "video"}]})
        with self.assertRaisesRegex(MediaVerificationError, "audio"):
            verify_probe(parse_probe(payload), expected_duration=10)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "file.bin"
            path.write_bytes(b"abc")
            self.assertEqual(sha256_file(path), hashlib.sha256(b"abc").hexdigest())

    def test_accepts_known_wst_ten_second_placeholder_for_long_video(self):
        payload = json.dumps({
            "format": {"duration": "3825.362"},
            "streams": [
                {"codec_type": "video", "width": 1920, "height": 1080},
                {"codec_type": "audio"},
            ],
        })

        try:
            verify_probe(parse_probe(payload), expected_duration=10.080, tolerance=5)
        except MediaVerificationError as error:
            self.fail(f"Known WST placeholder duration was rejected: {error}")

        with self.assertRaisesRegex(MediaVerificationError, "duration"):
            verify_probe(parse_probe(payload), expected_duration=11.000, tolerance=5)


if __name__ == "__main__":
    unittest.main()
