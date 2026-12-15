from dataclasses import dataclass


@dataclass(frozen=True)
class TextTrack:
    track_id: str
    name: str
    language_code: str
    text_type: str
    text_source: str
    status: str


@dataclass(frozen=True)
class VideoItem:
    video_id: str
    title: str
    page_url: str
    published_at: str | None
    duration: float
    playback_id: str
    requires_membership: bool
    text_tracks: tuple[TextTrack, ...]

