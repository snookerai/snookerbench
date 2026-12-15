import base64
import json
import unittest

from snookerbench.download.manifest import ManifestError, redact_url, validate_manifest_url


def token(exp=4102444800):
    def part(value):
        raw = json.dumps(value, separators=(",", ":")).encode()
        return base64.urlsafe_b64encode(raw).decode().rstrip("=")
    return f"{part({'alg': 'RS256'})}.{part({'exp': exp})}.signature"


class ManifestTests(unittest.TestCase):
    def test_accepts_matching_signed_mux_manifest(self):
        url = f"https://stream.mux.com/playback-1.m3u8?token={token()}&redundant_streams=true"
        result = validate_manifest_url(url, "playback-1", now=2000000000)
        self.assertEqual(result.playback_id, "playback-1")
        self.assertEqual(result.expires_at, 4102444800)

    def test_rejects_mismatched_or_unsigned_manifest(self):
        with self.assertRaisesRegex(ManifestError, "playback ID"):
            validate_manifest_url(f"https://stream.mux.com/wrong.m3u8?token={token()}", "playback-1")
        with self.assertRaisesRegex(ManifestError, "signed token"):
            validate_manifest_url("https://stream.mux.com/playback-1.m3u8", "playback-1")

    def test_rejects_expired_token_and_redacts_query(self):
        url = f"https://stream.mux.com/playback-1.m3u8?token={token(100)}"
        with self.assertRaisesRegex(ManifestError, "expired"):
            validate_manifest_url(url, "playback-1", now=101)
        self.assertEqual(redact_url(url), "https://stream.mux.com/playback-1.m3u8?<redacted>")
        self.assertNotIn("signature", redact_url(url))


if __name__ == "__main__":
    unittest.main()
