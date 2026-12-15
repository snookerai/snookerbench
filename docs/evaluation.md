# Evaluation rules

`snookerbench/eval/score.py` combines the modules below. The thresholds and decision logic are the ones used for the paper; module names show where each rule lives.

## Parsing (`protocol.py`)

- The scorer reads only the last `<answer>…</answer>` block.
- The block must hold a JSON object with exactly `points` and `point_types`. Duplicate keys or non-finite numbers reject it.
- The route needs at least 3 points with coordinates in [0, 1000].
- Types must be `start`, `first_contact`, any of `cushion|ball_contact|turn`, then `stop`.
- Anything else counts as invalid. Invalid answers are never repaired or re-sampled.

## Distances (`metrics.py`, `route_quality.py`)

- Points are scaled to 1920×1080 pixels.
- MAE averages the absolute x and y errors.
- Acc@r uses Euclidean distance with thresholds of 20, 40 and 80 px. The paper reports P1/P2 at 20 px and stop at 80 px.
- Chamfer and discrete Fréchet are computed on 64-point arc-length resamples of the full route.

## Physical checks (`route_quality.physical_checks`)

Each prediction is projected onto a 1000×2000 table with the stroke's homography. Three checks follow, and each returns pass, fail, or not applicable:

- **In table.** Every vertex lies within 15 table units of the outer boundary.
- **First contact.** P2 must touch a legal pre-strike ball within the contact envelope: sum of radii, with an absolute tolerance of 8 and a relative tolerance of 0.35. The cue ball must approach from the front, and no ball may block the path earlier.
- **Cushion.** Each declared cushion vertex must lie in the rail band (75 units), and its incoming and outgoing directions must be consistent with a rebound.

If the calibration or the ball inventory is missing, the check is not applicable rather than failed. **PhysicalFail** = routes with at least one failed check ÷ valid routes with at least one decidable check.

## PredPass (`joint_physics.py`)

PredPass is computed on E, the predictions whose P2 lies within 20 px of the reference. A prediction passes when all of the following hold:

- it is in the table;
- first contact passes and the post-contact direction is on the forward side of the ideal stun tangent (≤ 90°);
- every declared cushion passes (three-point routes have no cushion to check).

Unknown evidence is never counted as a pass. A failed contact check that the same detector also fails on the reference is downgraded to unknown.

## Condition Pass (`screening.py`, `acceptance.py`)

Condition Pass is computed on the same E. It adds agreement with the observed reference:

- start error ≤ 10 px;
- stop RMSE ≤ 200 px;
- departure angle (P2→P3 against the reference on the rectified table) ≤ 60°;
- declared turns and secondary contacts must match the reference type at the same index within 40 px.

The stop and departure tolerances were chosen on human-labelled calibration frames only (precision 0.86 at the chosen point) and then frozen.

Routes that differ from the reference but are not shown to be wrong become `review`, not `fail`. Cond. Pass therefore says nothing about alternative plans with a different target or path. The full-cohort rate divides by all 256 strokes.

## Object-ball line for the collision-direction check

The paper scorer re-derived each recorded object-ball line from the source route files and checked it against their hashes. Those files are not released. The same lines are saved in `contexts.json` as `target_line_table`. The one line the paper's validator rejected is marked `target_line_validated: false` and is treated as unavailable.

With this, re-scoring the frozen predictions of the five original models reproduces the paper's acceptance report exactly: every per-stroke Condition Pass status, reason and feature, and the pass counts 73/58/29/10/15 out of 218/222/174/122/128 P2-eligible strokes. The check was run on 2026-12-11 against `pass-review-calibrated-v3-physics-20261112/report.json`.

## Camera classification (`eval/camera`)

This is the seven-class study: standard overhead, zoomed overhead, lower-left / lower-right pocket close-ups, middle-pocket shot, player close-up, and other. Each query uses five frames at 10/30/50/70/90 % of the segment, preceded by 14 fixed in-context examples. Scoring reports accuracy and macro-F1 (`camera/metrics.py`). The test set has 1,073 human-labelled segments.
