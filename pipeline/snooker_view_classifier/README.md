# Snooker View Classifier

This tool loads DINOv3 once, batches all frame inference on the GPU, writes one
atomic NumPy shard per frame for safe resume, consolidates frame and scene features,
then produces PCA + HDBSCAN clusters, prototype labels, and contact sheets.

```bash
conda env create -f environment.yml
conda run -n snooker-view-dinov3 snooker-view-download-model --output /path/to/models
conda run -n snooker-view-dinov3 snooker-view-classifier extract \
  --manifest /path/to/preprocess/frame_manifest.csv \
  --output /path/to/features --model /path/to/model --batch-size 16
conda run -n snooker-view-dinov3 snooker-view-classifier cluster \
  --features /path/to/features --output /path/to/view_labels.csv
conda run -n snooker-view-dinov3 snooker-view-classifier contact-sheets \
  --labels /path/to/view_labels.csv --frames /path/to/preprocess/frames \
  --output /path/to/contact_sheets
```

Re-running `extract` skips completed shards. The provisional semantic prototypes are
the reviewed scenes: clean overhead 0003/0006, occluded overhead 0008, and
other views 0001/0002/0004/0005/0007. Inspect contact sheets before treating labels as
ground truth.
