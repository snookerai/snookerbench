# Processing pipeline

Long broadcasts become stroke-level route labels in the order below. Every module is a folder in `pipeline/`. The modules locate each other through these sibling folder names, so do not rename them. Each folder's README describes its options and design.

| # | Stage | Module | Main entry | Notes |
|---|---|---|---|---|
| 1 | Inventory and batch setup | `snooker_processing` | `pipeline/process_matches.py inventory / init` | Finds long videos and writes a multi-GPU batch config. It does not start the batch |
| 2 | Split videos into games | `snooker_frame_splitter`, `snooker_frame_batch` | `snooker_frame_batch/worker.py` (via the generated `resume.sh`) | Scoreboard OCR (tesseract) finds game boundaries. One long video per GPU. Cuts that cannot be copied safely are re-encoded with NVENC |
| 3 | Pause candidates | `snooker_intermission` | `process.py` | Rule-based candidates for intermissions inside a game |
| 4 | Final pause rule | `snooker_pause_refine` | `audit.py`, `batch.py prepare`, `services.py` | Uses DINOv3 embeddings against `reference_bundle/`. Removes only continuous safe cores of at least 600 s and keeps 15/30 s margins |
| 5 | Human review | not released | — | Game cuts and pause decisions were checked by hand in an internal review tool. Stage 4 reads those decisions from a `pause_reviews` SQLite table when one is supplied |
| 6 | Collect games | `snooker_processing` | `export_dataset.py`, `process_matches.py collect` | Writes `dataset_manifest.csv` and hard-links the game clips |
| 7 | Overhead views | `snooker_view_classifier`, `snooker_overhead_filter` | `filter.py` | DINOv3 prototype classifier that keeps the standard overhead camera. On a human-labelled audit, 160 of 160 selected segments were correct and 1 overhead segment was missed |
| 8 | Visits and strokes | `snooker_qualifying` | `collection_run.py`, then `batch_run.py` | Score timeline from OCR, then visits (≥ 50 points preferred) and strokes from static–moving–static cue-ball intervals. Replays are kept off the live timeline |
| 9 | Ball tracks | `snooker_qualifying` (`detect.py`), `snooker_yolo_tracking` | `batch_run.py`, `run_all.py` | YOLO ball detector from snooker-yolo (not released yet). TAPNext++ tracking with reverse tracking and resets at view cuts |
| 10 | Typed routes | `snooker_qualifying` (`event_routes.py`, `export_events.py`), `snooker_result_pack` | `export_events.py` | Start, first contact, cushions, secondary contacts, turns and stop. Unresolved events are left unknown, never filled in. P2 is the cue-ball centre at contact |
| 11 | Dataset export | `snooker_dataset_export` | `export_dataset.py`, `prepare_release.py` | One JSONL row per stroke. Strokes with any missing event point, and the last stroke of every visit, are excluded. Train/test split by game |

Camera cuts were detected beforehand with PySceneDetect (`scenedetect` CLI, adaptive detector, `adaptive_t2_c10_min2s`) by `snooker_scene_detect`. The stages read its scene lists.

`snooker_frame_batch/inventory.py` keeps only titles that name a match. It accepts both `A vs B` and `A v B`.

`snooker_delivery_audit` is a read-only check that cross-checks finished batches against their published clips.

## Camera annotation (2026 World Championship)

Before the stroke pipeline, every camera shot of one full match (Kyren Wilson vs Stan Moody, 2026 round 1) was labelled by hand. These labels trained and audited the view classifier and the replay handling used above. The tools run in this order:

| # | Stage | Module | Main entry | Notes |
|---|---|---|---|---|
| A1 | Source video | `snooker_acquisition` | `acquire.py` | Seed-list downloader for the YouTube broadcast copy (yt-dlp), with a per-file manifest and archive. WST members' videos use `snookerbench/download` instead |
| A2 | Shot boundaries | `snooker_scene_detect` | `scene_pipeline.py` | PySceneDetect adaptive detector, then exact re-cut of each scene to MP4 |
| A3 | Replay bumpers | `snooker_replay_detector` | `snooker-replay-detector` CLI | Frame-by-frame normalized MSE against the two WST replay-bumper templates in `assets/` |
| A4 | Replay-first split | `snooker_replay_first`, `snooker_replay_scene_experiment`, `snooker_replay_refine` | `pipeline.py`, `run.py`, `refine.py` | Pairs bumpers into replay intervals first, then runs scene detection only on the live remainder, keeping original frame numbers. `refine` re-cuts uncertain boundaries around the bumper animation |
| A5 | Sample frames | `snooker_view_preprocess` | `snooker-view-preprocess` CLI | Three frames per shot (20/50/80 %) for labelling and DINOv3 |
| A6 | View classifier | `snooker_view_classifier` | see stage 7 | DINOv3 prototypes, used to pre-sort shots |

The labels were entered in an internal labelling web app, and open replay intervals were checked on a review page. Neither tool is released.

`snooker_scene_batch` holds the resumable drivers that ran A2–A3 over the whole downloaded inventory. They read the download state database in `$SNOOKER_WORKSPACE` and use the sibling modules above. `titles.py` groups WST titles into qualifying, main draw, Judgement Day, interviews and historical videos.

## External assets

- **Ball detector weights.** These come from the snooker-yolo project, which is not released yet (see the TODO list in the README). Pass the path of a YOLO ball detector in the stroke config (`ball_model`).
- **DINOv3 ViT-S/16.** `snooker_view_classifier/snooker_view_classifier/download_model.py` downloads it, or set `DINOV3_MODEL` to a local copy.
- **TAPNext++.** Place a TAPNet checkout under the tracking framework's `vendor/` folder, as described in `snooker_yolo_tracking/README.md`.
- **Reference images.** `reference_bundle/` holds the fixed pause and overhead reference frames, with hashes. Run `process_matches.py references` once to resolve them for your installation.

## What is not here

Not included:
- The review and labelling web interfaces: game-cut and pause review, the camera labelling app, replay review and the clip viewer. The batch tools no longer write HTML report pages; they write JSON.
- Server deployment scripts, systemd units for the original machines, and workspace migration tools.
- The GPU-encoder benchmark, and the TAPNext comparison and fine-tuning experiments.
- The labels themselves. The camera annotations and processed clips are research data and are not released.
- One-off repair and diagnosis scripts.
- The teacher-rationale generation and review tools used to build the expert CoT data. They are not released yet; `snooker-vlm` consumes their output through `prepare_sft --context`.
