# Snooker replay detector

This tool scans every frame of every scene clip and compares it with one or
more fixed replay-bumper templates using normalized mean squared error (MSE).
It uses a thread pool across scene files and writes replay as an **auxiliary**
label, so it never replaces an exclusive camera-view label.

## Output

- `replay_labels.csv`: one auditable row per scene, including minimum MSE,
  matched frame/time, status, and `auxiliary_labels=replay` for hits.
- `evidence/`: the best matching frame for every hit.
- `summary.json`: scan settings and counts.

## Current 2026 template

The two templates are frames 5 and 6 (zero-based) from `scene-0031.mkv`.
They intentionally cover two adjacent phases of the animated bumper.

```bash
ffmpeg -i clips/scene-0031.mkv \
  -vf 'select=eq(n\,5)+eq(n\,6)' -vsync 0 \
  assets/replay-template-%02d.png
```

## Run

```bash
python -m snooker_replay_detector \
  --clips-dir /path/to/full_video/clips \
  --template assets/replay-template-01.png \
  --template assets/replay-template-02.png \
  --output-dir /path/to/full_video/replay_detection/mse_v1 \
  --threshold 0.001 \
  --workers 4
```

MSE is normalized to the range 0–1; lower is more similar. The scan always
checks every decoded frame. Start with `0.001`, review the saved evidence and
the lowest-scoring negatives, then tighten the threshold if necessary.
