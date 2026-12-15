# Snooker acquisition

Root: `$SNOOKER_DATA_ROOT/`

## Safety and rights boundary

- BBC/iPlayer: do not use this tool for iPlayer. BBC permits only its own download button in an authorized environment, for time-limited iPlayer use. Do not extract player media, use cookies, VPNs, geo-bypass, DRM tools, or login automation.
- YouTube: an official uploader proves provenance, not permission to make a research copy. Keep `authorization_basis=PENDING_RIGHTS_CONFIRMATION` until WST/BBC/another rights holder gives written permission, or counsel documents an applicable legal exception.
- The script contains no cookie, login, geo-bypass, or DRM options; the only network setting is an optional plain HTTP proxy for YouTube. It rejects channels outside its small official-channel allowlist.
- `download` is locked unless `CONFIRM_DOWNLOAD_RIGHTS=YES` is set deliberately.

## Requirements

Python 3.10+, `ffmpeg`/`ffprobe`, and a recent `yt-dlp` (old distribution packages often fail on YouTube). Metadata and media downloads need an approved outbound route. To update yt-dlp in the user environment:

```bash
python3 -m pip install --user --upgrade yt-dlp
~/.local/bin/yt-dlp --version
```

## Catalog first (no media download)

```bash
cd pipeline/snooker_acquisition
python3 acquire.py catalog --limit 1
```

If the machine reaches YouTube only through an approved HTTP proxy, pass it explicitly (otherwise `HTTPS_PROXY` is used when set):

```bash
export SNOOKER_PROXY=http://proxy-host:port
export YTDLP_BIN="/path/to/yt-dlp"
python3 acquire.py catalog --limit 1
```

Use `SNOOKER_PROXY=none` to force a direct connection. The proxy is intended only for the YouTube/WST fallback. Do not use it for BBC/iPlayer.

This writes:

- `$SNOOKER_DATA_ROOT/manifests/manifest.csv`
- `$SNOOKER_DATA_ROOT/manifests/manifest.jsonl`

The manifest records URL, title, channel, upload date, duration, maximum available resolution, audio availability/languages, subtitles, automatic captions, status, local path, rights basis, timestamp, and errors.

## One-item authorized download test

Run only after replacing the seed's rights basis with the documented permission/legal basis:

```bash
cd pipeline/snooker_acquisition
CONFIRM_DOWNLOAD_RIGHTS=YES python3 acquire.py download --limit 1
```

Media is organized as:

```text
$SNOOKER_DATA_ROOT/<source>/<year>/<match>/
```

The downloader prefers up to 1080p, preserves the best audio, requests English human and automatic subtitles when available, embeds subtitles into MKV, saves thumbnail and info JSON, resumes partial transfers, avoids overwrites, and keeps a download archive.

After download, `ffprobe` verifies the actual video resolution, duration, audio tracks and embedded subtitle tracks. Those values are appended to both manifests. Existing manifest rows are retained across limited or resumed runs.

## Scale up

Add only vetted official/authorized URLs to `seeds.tsv`, catalog them, inspect the channel and manifest, then run:

```bash
CONFIRM_DOWNLOAD_RIGHTS=YES python3 acquire.py download
```

For unattended runs:

```bash
nohup env CONFIRM_DOWNLOAD_RIGHTS=YES python3 acquire.py download > acquisition.log 2>&1 &
```

Do not add cookies, account credentials, VPN/proxy settings, or extractor options intended to defeat access controls.
