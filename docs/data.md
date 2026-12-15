# Data

The full release is the [SnookerBench dataset on ModelScope](https://modelscope.cn/datasets/snookerai/SnookerBench) (CC BY-NC 4.0). Its dataset card documents every file. This repository carries only the test split, so you can score without downloading anything else.

## Test split (in this repository)

The file `data/test/manifest.jsonl` has one row per stroke: 256 strokes from 17 games, split into 142 direct, 90 one-cushion and 24 multi-cushion routes. `train.jsonl` in the dataset uses the same row format.

| Field | Meaning |
|---|---|
| `id`, `source_id` | stable stroke id (first 20 hex digits of SHA-256 of `source_id`), and the pipeline's game/visit/stroke path |
| `image`, `image_sha256` | pre-strike frame `images/<sha256>.jpg`, 1920×1080, and the SHA-256 of the JPEG we used |
| `image_dhash` | 256-bit difference hash of that frame, used to check rebuilt images |
| `target_colour`, `ball_class` | ball on given in the prompt, and its red/colour class |
| `points_px`, `points_1000` | reference route in original pixels and in prompt units |
| `point_types` | `start`, `first_contact`, `cushion` / `ball_contact` / `turn`, `stop` |
| `route_type`, `cushion_count` | `direct_no_cushion`, `one_cushion`, `multi_cushion` |
| `event_supported` | every interior event has local multi-frame support; used for event-order accuracy |
| `source_flags`, `source_gaps` | unresolved observation intervals and other provenance flags, kept rather than filtered |
| `frame_key` | match and game (`frame-NNNN` is the game number) |
| `source` | `wst_content_id`, `match_title`, `game`, `video_sha256` of the broadcast we processed, and the broadcast times `image_time_s` (the input frame) and `strike_time_s` |
| `metadata` | pipeline provenance: visit, stroke, per-point status and times within the game clip, label origin |

The file `data/test/contexts.json` holds the scoring context for each stroke:
- `calibration.homography`: image to 1000×2000 table;
- the detected pre-strike `balls` and `cue`, and `legal_balls`;
- `target_table` and `target_line_table`, when the recorded object-ball line is supported.

Its `limitations` field says what these automatic contexts do not guarantee.

## Images

Frames are not distributed. `snookerbench-rebuild-images` cuts them from your own downloads of the broadcasts (see the README). The broadcast time of a frame is the game's start in the broadcast plus the frame's time in the game clip. Every game clip was cut losslessly from the broadcast, so this mapping is exact. `sources/games.csv` in the dataset lists each game's start time.

## Labels

Reference routes come from the automatic pipeline (`metadata.label_origin = automatic_pipeline`), not from hand annotation. Points are typed by how they were obtained (`metadata.source_point_statuses`): observed in a static overhead view, or reconstructed from table geometry across a camera cut. All 6,654 released routes replay in our physics simulator. Strokes with any missing event point, and the last stroke of every visit, are excluded.

## Chain-of-thought rationales

`cot/train_cot.jsonl` in the dataset pairs 3,283 training strokes with coaching rationales. Gemini 4 Argon generated them under expert guidance, and three human experts reviewed them. The rationale reads the layout, picks the pot, traces the cue ball through contact and cushions, and relates the leave to the next shot. The notes are generated explanations, not a record of the players' reasoning. The answer in each record equals the reference route of the same stroke in `train.jsonl`.
