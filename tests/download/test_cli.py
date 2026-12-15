import unittest

from snookerbench.download.cli import build_parser, format_queue_row, format_status_row


class CliTests(unittest.TestCase):
    def test_parses_inventory_status_and_download_commands(self):
        parser = build_parser()
        inventory = parser.parse_args(["inventory", "a.json", "b.json", "--db", "state.sqlite3"])
        self.assertEqual(inventory.command, "inventory")
        self.assertEqual(len(inventory.files), 2)
        self.assertEqual(inventory.scope, "main-draw")
        inventory_all = parser.parse_args(["inventory", "a.json", "--scope", "all"])
        self.assertEqual(inventory_all.scope, "all")
        status = parser.parse_args(["status", "--db", "state.sqlite3"])
        self.assertEqual(status.command, "status")
        download = parser.parse_args([
            "download", "video-1", "--manifest-file", "private/url.txt", "--model", "base.en"
        ])
        self.assertEqual(download.video_id, "video-1")
        self.assertEqual(download.fragments, 8)
        transcribe = parser.parse_args([
            "transcribe", "video-1", "--model-dir", "models/whisper", "--device", "mps"
        ])
        self.assertEqual(transcribe.command, "transcribe")
        self.assertEqual(str(transcribe.model_dir), "models/whisper")
        self.assertEqual(transcribe.device, "mps")
        queue = parser.parse_args(["queue", "--db", "state.sqlite3", "--format", "tsv"])
        self.assertEqual(queue.command, "queue")
        self.assertEqual(queue.format, "tsv")

    def test_status_output_never_contains_secret_query(self):
        row = {
            "video_id": "v1",
            "title": "Match",
            "status": "FAILED",
            "output_path": None,
            "last_error": "https://stream.mux.com/id.m3u8?token=secret-token",
        }
        output = format_status_row(row)
        self.assertIn("v1", output)
        self.assertNotIn("secret-token", output)
        self.assertNotIn("token=", output)

    def test_queue_row_is_tab_separated_and_secret_free(self):
        row = {
            "video_id": "v1",
            "title": "Match\nSession",
            "expected_duration": 123.5,
            "playback_id": "playback-1",
            "status": "DISCOVERED",
            "output_path": None,
            "subtitle_path": None,
        }
        output = format_queue_row(row)
        self.assertEqual(
            output,
            "v1\tMatch Session\t123.500\tplayback-1\tDISCOVERED\t-\t-",
        )
        self.assertNotIn("token", output)


if __name__ == "__main__":
    unittest.main()
