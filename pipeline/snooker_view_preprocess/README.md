# Snooker View Preprocess

Independent, resumable frame extraction for scene clips. It samples each clip at
20%, 50%, and 80% by default, writes JPEGs atomically, and records every result in
`frame_manifest.csv`.

```bash
conda env create -f environment.yml
conda run -n snooker-view-preprocess snooker-view-preprocess \
  --input /path/to/clips --output /path/to/view_classification/dinov3/preprocess \
  --workers 6
```

Run the same command again to resume: existing non-empty JPEG files are skipped.
