# SnookerBench

Code for **SnookerBench: From Visual Perception to Physical Prediction**.

[Project page](https://snookerai.github.io/snookerbench/) · [Paper](https://arxiv.org/abs/XXXX.XXXXX) · [Dataset (ModelScope)](https://modelscope.cn/datasets/snookerai/SnookerBench) · [Training code](https://github.com/snookerai/snooker-vlm)

A vision-language model sees one pre-strike broadcast frame and is told the ball on. It must predict the cue-ball route as typed key points: start, first contact, cushions or secondary contacts, and stop. The reference routes are reconstructed from the video that follows the frame, and they are never shown to the model.

This repository holds everything except the training recipes:

| Part | Folder | What it does |
|---|---|---|
| Download | `snookerbench/download` | Inventories WST match videos and downloads the ones your own membership can play |
| Rebuild images | `snookerbench/rebuild_images.py` | Cuts the exact pre-strike frames of the released annotations out of your copies of the broadcasts |
| Evaluation | `snookerbench/eval` | Route scorer for the 256-stroke test split, an inference client, and the camera-classification study |
| Pipeline | `pipeline/` | Long broadcast → games → pauses removed → overhead views → strokes → ball tracks → typed routes → JSONL |
| Test annotations | `data/test/` | The 256 test strokes and their scoring contexts, so you can score without downloading anything else |

## Install

```bash
git clone https://github.com/snookerai/snookerbench && cd snookerbench
pip install -e .            # scorer, inference client, downloader: standard library only
pip install pillow          # image rebuild; also needs ffmpeg on PATH
pip install -e ".[pipeline]"  # only if you want to run the processing pipeline (GPU)
```

Python 3.10 or newer.

## Data

**We release annotations, not footage.** The broadcasts belong to their rights holders, so neither the videos nor the frames are redistributed. You get the images by downloading the broadcasts yourself and running the rebuild step below.

The [SnookerBench dataset](https://modelscope.cn/datasets/snookerai/SnookerBench) (CC BY-NC 4.0) contains:

| File | Content |
|---|---|
| `train.jsonl` | 6,398 training strokes from 397 games: reference cue-ball route, event types, ball on, provenance |
| `test.jsonl` | the 256 test strokes from 17 games (identical to `data/test/manifest.jsonl` here) |
| `test_contexts.json` | scoring context per test stroke: table homography, pre-strike balls, recorded object-ball line |
| `cot/train_cot.jsonl` | 3,283 expert-reviewed coaching rationales (chain of thought) for a subset of the training strokes |
| `sources/games.csv` | one row per game: WST video id, match title, game number, broadcast SHA-256, start and end time |

Train and test are split by game, so no game appears in both. Every row carries `source.wst_content_id` and `source.image_time_s`, the broadcast time of its pre-strike frame. The dataset card explains every field.

### Getting the images

1. **Download the broadcasts.** The 2026 World Championship qualifying sessions are on the WST website. `snookerbench-download` fetches only streams that your own logged-in membership can already play; it does not bypass paywalls or DRM. See [`docs/download.md`](docs/download.md).
2. **Rebuild the frames.**

   ```bash
   snookerbench-rebuild-images --manifest test.jsonl train.jsonl \
     --videos downloads/ --output SnookerBench/ --jobs 8
   ```

   The tool finds each video by the `[<video id>]` folder name that the downloader writes. It decodes the frame at `source.image_time_s` and writes `SnookerBench/images/<sha256>.jpg`, the path given in each row's `image` field. Each frame is checked against the row's 256-bit perceptual hash (`image_dhash`). A frame that is too far from the hash is rejected and listed in `rebuild_report.json`, not written. JPEG bytes depend on the encoder, so the file will usually not reproduce `image_sha256` exactly; the perceptual hash is the check that matters. `--check-video-sha256` also compares each broadcast with the one we processed.

   We ran this on our own copies of the 97 broadcasts: all 6,654 frames were rebuilt and passed the check, in about ten minutes with 24 workers.

To score the test split you need only the 256 test images. Pass `--manifest data/test/manifest.jsonl`.

## Evaluate a model

```bash
# 1) query any OpenAI-compatible endpoint (or a local `vllm serve`)
SNOOKERBENCH_API_KEY=... snookerbench-predict --images SnookerBench/ \
  --base-url https://api.example.com/v1 --model my-vlm --output runs/my-vlm.jsonl
# 2) score
snookerbench-score runs/my-vlm.jsonl --output runs/my-vlm.report.json
```

A predictions file has one JSON object per line: `{"id": ..., "response": "<raw model text>"}`, or `{"id": ..., "prediction": {"points": [...], "point_types": [...]}}`. Only the last `<answer>...</answer>` block in a response is parsed, and parsing is strict. A missing or invalid answer still counts in every full-cohort denominator.

### Task contract

```text
<answer>{"points": [[x1,y1], ..., [xn,yn]], "point_types": ["start","first_contact", ..., "stop"]}</answer>
```

- Coordinates are 0–1000 on each axis of the 1920×1080 frame.
- `P1` is the cue-ball centre at rest. `P2` is the cue-ball centre at first contact, not the object-ball centre.
- Interior points are typed `cushion`, `ball_contact` or `turn`.
- The prompt is `data/prompts/trajectory.txt`, with `{target}` replaced by `a red ball` or `the <colour> ball`.

### Metrics

All metrics are defined in Section 4 of the paper and computed in `snookerbench/eval/score.py`.

| Metric | Definition |
|---|---|
| P1 / P2 / Stop MAE | mean x/y absolute error in original pixels |
| Acc@r | share of strokes within r px (P1, P2: 20 px; stop: 80 px) |
| Chamfer, Fréchet | symmetric mean Chamfer and discrete Fréchet after 64-point arc-length resampling |
| PhysicalFail | among valid routes with at least one decidable check, the share with an explicit violation (table containment, first-contact geometry, declared cushion rebound) |
| PredPass | on the P2-aligned subset (P2 error ≤ 20 px), share passing the joint physical-geometry checks |
| Cond. Pass | on the same subset, share passing physical and reference-agreement screens (start ≤ 10 px, stop RMSE ≤ 200 px, departure ≤ 60°, event conditions); full-cohort pass divides by 256 |

The checks run on a rectified 1000×2000 table, using the per-stroke homography and pre-strike ball inventory in `data/test/contexts.json`. They are necessary geometric conditions, not a full dynamic simulation. A pass also does not mean the shot was potted. [`docs/evaluation.md`](docs/evaluation.md) lists every rule and threshold, including the seven-class camera study in `snookerbench/eval/camera`.

## Train a model

The SFT and RL recipes, the reward functions and the exact verl fork used in the paper are in [snooker-vlm](https://github.com/snookerai/snooker-vlm). It reads `train.jsonl`, `cot/train_cot.jsonl` and the rebuilt images.

## Rebuild the dataset from scratch

[`docs/pipeline.md`](docs/pipeline.md) walks through the eleven stages, from a long broadcast to one JSONL row per stroke, and the camera-annotation tools. Each `pipeline/<module>/README.md` documents that module; some are in Chinese. The pipeline needs GPUs, `ffmpeg`, `tesseract` and a snooker ball detector. Some stages had a human review step in an internal web tool that is not released.

## TODO

- [ ] Release the snooker ball and table detector (the snooker-yolo code and weights). Stage 9 of the pipeline (ball tracks) needs it. Until then, the pipeline cannot be re-run end to end from this repository alone; pass your own YOLO ball-detector weights as `ball_model` in the stroke config. Evaluation and image rebuild do not need it.
- [ ] Release the teacher-rationale generation and review tools behind the expert CoT data. `snooker-vlm` already reads their output.
- [ ] Add the arXiv link and the author list once the paper is public.

## Citation

```bibtex
@article{snookerbench2026,
  title   = {SnookerBench: From Visual Perception to Physical Prediction},
  author  = {Anonymous},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

## License

Code: [MIT](LICENSE). Annotations (`data/test/` here and the ModelScope dataset): CC BY-NC 4.0. Broadcast footage belongs to its rights holders. No video is redistributed; the repository contains only the still frames the pipeline needs (pause and overhead references, two replay-bumper templates, test fixtures). Downloading it is subject to the provider's terms.
