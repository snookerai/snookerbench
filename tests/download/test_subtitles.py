import tempfile
import unittest
from pathlib import Path

from snookerbench.download.models import TextTrack
from snookerbench.download.subtitles import (
    SubtitleError,
    build_official_vtt_url,
    build_whisper_command,
    select_official_english_track,
    validate_srt,
)


def track(track_id="text-1", name="English", language="en", status="ready", source="generated_vod"):
    return TextTrack(track_id, name, language, "subtitles", source, status)


class SubtitleTests(unittest.TestCase):
    def test_prefers_ready_english_subtitle_and_rejects_storyboard(self):
        selected = select_official_english_track((
            track("story", "storyboard", "en", source="storyboard"),
            track(),
        ))
        self.assertEqual(selected.track_id, "text-1")
        self.assertIsNone(select_official_english_track((track(status="preparing"),)))

    def test_builds_signed_mux_text_url(self):
        master = "https://stream.mux.com/playback-1.m3u8?token=secret&redundant_streams=true"
        self.assertEqual(
            build_official_vtt_url(master, "playback-1", "text-1"),
            "https://stream.mux.com/playback-1/text/text-1.vtt?token=secret",
        )

    def test_builds_whisper_command_and_validates_srt(self):
        command = build_whisper_command(
            Path("audio.wav"), Path("subs"), "base.en", Path("models/whisper"), "mps"
        )
        self.assertIn("--model", command)
        self.assertEqual(command[command.index("--model") + 1], "base.en")
        self.assertEqual(command[command.index("--output_format") + 1], "all")
        self.assertEqual(command[command.index("--model_dir") + 1], "models/whisper")
        self.assertEqual(command[command.index("--device") + 1], "mps")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.srt"
            path.write_text("1\n00:00:00,000 --> 00:00:02,000\nWelcome.\n", encoding="utf-8")
            validate_srt(path)
            path.write_text("not timed", encoding="utf-8")
            with self.assertRaises(SubtitleError):
                validate_srt(path)

    def test_builds_srt_only_whisper_command(self):
        command = build_whisper_command(
            Path("audio.wav"),
            Path("subs"),
            output_format="srt",
        )
        self.assertEqual(command[command.index("--output_format") + 1], "srt")


if __name__ == "__main__":
    unittest.main()
