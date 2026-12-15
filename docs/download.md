# Downloading match videos

SnookerBench uses the 2026 World Championship recordings from the WST website, plus one YouTube edit (Wilson–Moody) for the camera study. The downloader only fetches streams that **your own logged-in membership can already play**.

- It does not bypass paywalls, membership checks or DRM.
- It does not include credentials.
- Do not share cookies, signed stream tokens or full manifest URLs. The signed URLs are short-lived and personal.

## How it works

A WST video page is a single-page app. Its player loads an HLS manifest from Mux:

```text
https://stream.mux.com/<playback-id>.m3u8?token=<short-lived token>
```

`yt-dlp` cannot open the page URL itself, but it can download that manifest. The downloader adds bookkeeping around this step:

1. **Inventory.** Import the WST API JSON that you saved from your browser session. Normalize the items, drop duplicates, and keep the main-draw sessions (or `--scope all`). Each item records its expected duration and Mux playback id.
2. **Capture.** In your browser, play the target video, copy the `stream.mux.com/<id>.m3u8?token=...` request from the developer tools, and write it to a local file. The page also preloads other videos (related cards, previews). This is why `download` checks that the manifest's playback id and token match the inventory item before it starts.
3. **Download and verify.** `yt-dlp` fetches the best video+audio and remuxes to MP4. `ffprobe` then checks the duration against the inventory (±5 s by default). Files that fail the check are rejected, not renamed into place. A SQLite state file makes every step resumable.
4. **Optional subtitles.** Whisper transcription runs locally. The benchmark itself does not use it.

```bash
snookerbench-download inventory saved_api/*.json --db state/wst.sqlite3 --export data/inventory.json
snookerbench-download status --db state/wst.sqlite3
snookerbench-download download <video_id> --manifest-file private/<video_id>.url --db state/wst.sqlite3 \
  --no-transcribe
```

Keep `private/` and `state/` out of version control; `.gitignore` already excludes them. Downloaded files keep their original titles and the WST id, e.g. `origin_videos/<title> [<id>]/`. The pipeline uses this naming to trace each game back to its source.

## Requirements

`yt-dlp`, `ffmpeg`/`ffprobe`. Whisper (`openai-whisper`) is needed only for transcription.
