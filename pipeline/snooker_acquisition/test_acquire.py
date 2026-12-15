import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location("acquire", Path(__file__).with_name("acquire.py"))
acquire = importlib.util.module_from_spec(SPEC)
assert SPEC.loader
SPEC.loader.exec_module(acquire)


class PathTests(unittest.TestCase):
    def test_clean_relative_path_preserves_safe_schedule_hierarchy(self):
        self.assertEqual(
            acquire.clean_relative_path("world_championship/round_1/Kyren vs Stan"),
            Path("world_championship/round_1/Kyren_vs_Stan"),
        )

    def test_clean_relative_path_drops_traversal_segments(self):
        self.assertEqual(
            acquire.clean_relative_path("../../round_1/match"),
            Path("round_1/match"),
        )


class ProxyTests(unittest.TestCase):
    def test_yt_dlp_binary_prefers_bundled_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "acquire.py"
            bundled = Path(tmp) / "bin/yt-dlp"
            bundled.parent.mkdir()
            bundled.write_text("#!/bin/sh\n")
            bundled.chmod(0o755)
            with patch.object(acquire, "__file__", str(script)), patch.dict(os.environ, {}, clear=True):
                self.assertEqual(acquire.yt_dlp_binary(), str(bundled.resolve()))

    def test_proxy_args_uses_explicit_snooker_proxy(self):
        with patch.dict(os.environ, {"SNOOKER_PROXY": "http://127.0.0.1:7890"}, clear=True):
            self.assertEqual(acquire.proxy_args(), ["--proxy", "http://127.0.0.1:7890"])

    def test_proxy_args_falls_back_to_https_proxy(self):
        with patch.dict(os.environ, {"HTTPS_PROXY": "http://127.0.0.1:7890"}, clear=True):
            self.assertEqual(acquire.proxy_args(), ["--proxy", "http://127.0.0.1:7890"])

    def test_proxy_args_can_be_disabled(self):
        with patch.dict(os.environ, {"SNOOKER_PROXY": "none", "HTTPS_PROXY": "http://127.0.0.1:7890"}, clear=True):
            self.assertEqual(acquire.proxy_args(), [])

    def test_aria2_is_used_for_resumable_parallel_downloads_when_available(self):
        with patch.dict(os.environ, {"SNOOKER_USE_ARIA2": "1"}, clear=True):
            with patch.object(acquire.shutil, "which", return_value="/usr/bin/aria2c"):
                args = acquire.external_downloader_args()
        self.assertEqual(args[:2], ["--downloader", "aria2c"])
        self.assertIn("-c", args[-1])

    def test_native_downloader_is_fallback_when_aria2_is_missing(self):
        with patch.dict(os.environ, {"SNOOKER_USE_ARIA2": "1"}, clear=True):
            with patch.object(acquire.shutil, "which", return_value=None):
                self.assertEqual(acquire.external_downloader_args(), [])

    def test_native_downloader_is_default_even_when_aria2_exists(self):
        with patch.dict(os.environ, {}, clear=True):
            with patch.object(acquire.shutil, "which", return_value="/usr/bin/aria2c"):
                self.assertEqual(acquire.external_downloader_args(), [])

    def test_native_fragment_downloads_default_to_four_workers(self):
        parallel_args = getattr(acquire, "native_parallel_args", lambda: [])
        self.assertEqual(parallel_args(), ["--concurrent-fragments", "4"])


class RetryTests(unittest.TestCase):
    def test_resilient_download_is_exposed_as_a_cli_mode(self):
        self.assertIn("download-resilient", getattr(acquire, "CLI_MODES", ()))

    def test_failed_download_recovers_then_retries_from_existing_parts(self):
        events = []

        def operation(attempt):
            events.append(("download", attempt))
            return 0 if attempt == 2 else 1

        def recover(attempt):
            events.append(("recover", attempt))
            return 0

        retry = getattr(acquire, "run_with_retries", lambda **kwargs: -1)
        result = retry(
            operation=operation,
            recover=recover,
            max_attempts=3,
            delay_seconds=30,
            sleeper=lambda seconds: events.append(("sleep", seconds)),
            reporter=lambda message: None,
        )

        self.assertEqual(result, 0)
        self.assertEqual(
            events,
            [("download", 1), ("recover", 1), ("sleep", 30), ("download", 2)],
        )

    def test_retry_stops_after_configured_attempt_limit(self):
        attempts = []
        retry = getattr(acquire, "run_with_retries", lambda **kwargs: -1)
        result = retry(
            operation=lambda attempt: attempts.append(attempt) or 7,
            recover=lambda attempt: 0,
            max_attempts=2,
            delay_seconds=0,
            sleeper=lambda seconds: None,
            reporter=lambda message: None,
        )
        self.assertEqual(result, 7)
        self.assertEqual(attempts, [1, 2])

    def test_resilient_mode_runs_download_then_vpn_recovery_then_download(self):
        calls = []
        returncodes = iter([1, 0, 0])

        def runner(command):
            calls.append(command)
            return type("Result", (), {"returncode": next(returncodes)})()

        resilient = getattr(acquire, "resilient_download", lambda **kwargs: -1)
        result = resilient(
            root=Path("/data"),
            seeds=Path("seeds.tsv"),
            limit=1,
            max_attempts=3,
            delay_seconds=0,
            runner=runner,
            sleeper=lambda seconds: None,
            reporter=lambda message: None,
        )

        self.assertEqual(result, 0)
        self.assertEqual(calls[0][2], "download")
        self.assertEqual(calls[1], ["bash", "-ic", "vpn select"])
        self.assertEqual(calls[2][2], "download")


class ManifestTests(unittest.TestCase):
    def test_write_manifest_preserves_unrelated_existing_rows_and_updates_url(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old_a = {field: "" for field in acquire.FIELDS}
            old_a.update(url="https://example/a", download_status="metadata_failed")
            old_b = {field: "" for field in acquire.FIELDS}
            old_b.update(url="https://example/b", download_status="downloaded")
            acquire.write_manifest([old_a, old_b], root)

            new_a = dict(old_a)
            new_a["download_status"] = "cataloged"
            acquire.write_manifest([new_a], root)

            lines = (root / "manifests/manifest.jsonl").read_text().splitlines()
            rows = [json.loads(line) for line in lines]
            self.assertEqual([row["url"] for row in rows], ["https://example/a", "https://example/b"])
            self.assertEqual(rows[0]["download_status"], "cataloged")
            self.assertEqual(rows[1]["download_status"], "downloaded")


class MediaProbeTests(unittest.TestCase):
    def test_summarize_probe_reports_video_audio_and_subtitle_tracks(self):
        probe = {
            "streams": [
                {"codec_type": "video", "width": 1920, "height": 1080, "codec_name": "h264"},
                {"codec_type": "audio", "codec_name": "aac", "tags": {"language": "eng"}},
                {"codec_type": "subtitle", "codec_name": "webvtt", "tags": {"language": "eng"}},
            ],
            "format": {"duration": "123.45"},
        }
        self.assertEqual(
            acquire.summarize_probe(probe),
            {
                "downloaded_resolution": "1920x1080",
                "downloaded_audio_tracks": "aac:eng",
                "downloaded_subtitle_tracks": "webvtt:eng",
                "downloaded_duration_seconds": 123.45,
            },
        )


if __name__ == "__main__":
    unittest.main()
