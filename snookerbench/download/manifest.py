import base64
import json
import time
from dataclasses import dataclass
from urllib.parse import parse_qs, urlsplit, urlunsplit


class ManifestError(ValueError):
    pass


@dataclass(frozen=True)
class ValidatedManifest:
    url: str
    playback_id: str
    expires_at: int


def redact_url(url: str) -> str:
    parsed = urlsplit(url)
    query = "<redacted>" if parsed.query else ""
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, query, ""))


def _decode_payload(token: str) -> dict:
    parts = token.split(".")
    if len(parts) < 2:
        raise ManifestError("Malformed signed token")
    encoded = parts[1] + "=" * (-len(parts[1]) % 4)
    try:
        return json.loads(base64.urlsafe_b64decode(encoded))
    except (ValueError, json.JSONDecodeError) as error:
        raise ManifestError("Malformed signed token") from error


def validate_manifest_url(url: str, expected_playback_id: str, now: float | None = None) -> ValidatedManifest:
    parsed = urlsplit(url)
    if parsed.scheme != "https" or parsed.hostname != "stream.mux.com":
        raise ManifestError("Manifest must use HTTPS stream.mux.com")
    filename = parsed.path.rsplit("/", 1)[-1]
    playback_id = filename.removesuffix(".m3u8")
    if not filename.endswith(".m3u8") or playback_id != expected_playback_id:
        raise ManifestError("Manifest playback ID does not match the WST video")
    query = parse_qs(parsed.query)
    token = query.get("token", [""])[0]
    if not token:
        raise ManifestError("Manifest has no signed token")
    payload = _decode_payload(token)
    expires_at = int(payload.get("exp") or 0)
    if not expires_at:
        raise ManifestError("Signed token has no expiry")
    current = time.time() if now is None else now
    if expires_at <= current:
        raise ManifestError("Signed token has expired")
    return ValidatedManifest(url=url, playback_id=playback_id, expires_at=expires_at)
