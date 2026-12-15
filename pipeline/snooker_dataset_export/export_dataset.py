#!/usr/bin/env python3
"""Export clean pre-shot images + variable-length trajectories, without rewards."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import tempfile

from PIL import Image

VERSION = 3
COLOURS = {'red', 'yellow', 'green', 'brown', 'blue', 'pink', 'black'}
CANVAS = (1920, 1080)  # coordinates in the existing event pipeline


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def json_line(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n'


def frame_key(config):
    """Unify split clips and sessions belonging to the same physical frame."""
    frame = config.get('frame')
    if type(frame) is not int or frame < 1:
        raise ValueError('Missing/invalid physical frame number')
    segment = re.fullmatch(r'frame-(\d+)(?:-[a-z]+)?', config.get('segment_id', ''), re.I)
    if not segment or int(segment[1]) != frame:
        raise ValueError('Frame number disagrees with segment_id')
    title = config.get('match_title', '').strip()
    title = re.sub(r'\s*\(Session\s+\d+\)', '', title, flags=re.I)
    title = ' '.join(title.casefold().split())
    parts = re.split(r'\s*[-–—]\s*(?=\d{4}\b)', title, maxsplit=1)
    fixture, competition = parts if len(parts) == 2 else (title, '')
    players = re.split(r'\s+vs\.?\s+', fixture)
    if len(players) != 2 or not competition:
        raise ValueError(f'Cannot establish physical match identity: {title!r}')
    return f'{" vs ".join(sorted(players))} - {competition} / frame-{frame:04d}'


def select_splits(groups, fraction, seed, frozen=None):
    if not 0 < fraction < 1:
        raise ValueError('test_fraction must be between 0 and 1')
    keys = sorted(groups)
    if len(keys) < 2:
        raise ValueError('Need at least two eligible physical frames for a train/test split')
    if frozen is not None:
        if set(frozen) != set(keys) or any(v not in ('train', 'test') for v in frozen.values()):
            raise ValueError('Frozen manifest must match exactly the eligible physical frames')
        if set(frozen.values()) != {'train', 'test'}:
            raise ValueError('Frozen split must contain both train and test frames')
        return dict(frozen)
    ordered = sorted(keys, key=lambda k: digest(f'{seed}\0{k}'.encode()))
    count = min(len(keys) - 1, max(1, math.floor(len(keys) * fraction + .5)))
    test = set(ordered[:count])
    return {k: 'test' if k in test else 'train' for k in keys}


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def visit_end(shots, score_events):
    """Resolve the last scoring stroke from the ORIGINAL visit, before filtering.

    next_shot_id=None also means unresolved adjacency in this pipeline; it must
    not be used to identify the last stroke. Fail closed on ambiguous metadata.
    """
    if not isinstance(score_events, list) or not score_events:
        raise ValueError('Original visit score_events missing')
    events = {}
    for e in score_events:
        n, t = e.get('id'), e.get('score_time_s')
        if type(n) is not int or n < 1 or n in events or not finite(t):
            raise ValueError('Invalid original scoring event identity/time')
        events[n] = t
    ordered = sorted(events)
    if any(events[b] <= events[a] for a, b in zip(ordered, ordered[1:])):
        raise ValueError('Scoring event order disagrees with timestamps')
    ids = set()
    for s in shots:
        match = re.fullmatch(r'shot-(\d+)', s.get('id', ''))
        n = int(match[1]) if match else None
        if n not in events or n in ids:
            raise ValueError('Shot identity disagrees with original scoring visit')
        ids.add(n)
        t = s.get('score_time_s')
        if not finite(t) or abs(t - events[n]) > .001:
            raise ValueError('Shot score timestamp disagrees with original visit')
    return next((s['id'] for s in shots if int(s['id'].split('-')[1]) == ordered[-1]),
                f'shot-{ordered[-1]:03d}')


def prompt_target(shot):
    """Use existing ball labels; unresolved identity need not mean unknown class."""
    colour = shot.get('target_colour')
    if colour in COLOURS:
        return 'red ball' if colour == 'red' else f'coloured ball, specifically the {colour} ball'
    ball_class = shot.get('ball_class')
    if ball_class == 'red':
        return 'red ball'
    if ball_class in ('colour', 'color', 'coloured', 'colored'):
        return 'coloured ball'
    return None


def assess(shot, quality='complete'):
    """Eligibility is separate from the source's human-review/training flags."""
    if quality != 'complete':
        raise ValueError('Only complete-point selection is supported; suspicious flags are not exclusion reasons')
    reasons = []
    points = shot.get('cue_points') or []
    if prompt_target(shot) is None:
        reasons.append('ball_class_unresolved')
    if not points:
        reasons.append('no_event_points')
    elif len(points) < 3:
        reasons.append('fewer_than_three_points')
    if points:
        if points[0].get('kind') != 'stationary_start' or points[0].get('name') != 'p1':
            reasons.append('invalid_start_event')
        if len(points) < 2 or points[1].get('kind') != 'first_contact' or points[1].get('name') != 'p2':
            reasons.append('invalid_first_contact_event')
        if points[-1].get('kind') != 'rest':
            reasons.append('missing_terminal_event')
        if [p.get('name') for p in points] != [f'p{i+1}' for i in range(len(points))]:
            reasons.append('invalid_point_order')
        for p in points:
            xy = p.get('pixel')
            if xy is None:
                reasons.append('unlocated_event')
            elif not isinstance(xy, list) or len(xy) != 2 or not all(finite(v) for v in xy):
                reasons.append('invalid_coordinate')
            elif not (0 <= xy[0] < CANVAS[0] and 0 <= xy[1] < CANVAS[1]):
                reasons.append('coordinate_out_of_bounds')
    if not shot.get('input_image'):
        reasons.append('missing_input_image')
    return sorted(set(reasons))


SYSTEM_PROMPT = 'You predict the ordered cue-ball trajectory for a snooker shot from its pre-shot image.'


def make_row(shot, context, split):
    colour = shot.get('target_colour')
    target = prompt_target(shot)
    if target is None:
        raise ValueError('Prompt requires an existing red/colour label')
    prompt = (
        f'<image>\nThe ball on for this shot is a {target}. '
        'Predict the full ordered sequence of cue-ball trajectory points. '
        'P1 is the cue-ball centre before the shot. P2 is the cue-ball centre at its first contact with the target ball '
        '(not the target-ball centre or the surface contact point). '
        'Subsequent points describe cushion contacts, further ball contacts or significant turns, and the terminal position. '
        'The number of points is variable and must be at least 3; do not pad or truncate it. '
        'Use integer coordinates from 0 to 1000, with origin at the top left, x increasing rightwards and y downwards. '
        'Return <answer>{"points":[[x1,y1],[x2,y2],...]}</answer>.'
    )
    points = shot['cue_points']
    info = {
        **{k: v for k, v in context.items() if k != 'image'},
        'split': split, 'target_colour': colour,
        'ball_class': shot.get('ball_class'),
        'prompt_ball_label_source': 'target_colour' if colour in COLOURS else 'ball_class',
        'source_event_blockers': (shot.get('event_route') or {}).get('blockers', []),
        'source_observation_gaps': (shot.get('event_route') or {}).get('gaps', []),
        'next_colour_after_red': shot.get('next_colour_after_red'),
        'next_colour_status': shot.get('next_colour_status'),
        'input_time_s': shot.get('input_time_s'), 'strike_time_s': shot.get('strike_time_s'),
        'source_training_eligible': shot.get('training_eligible'),
        'source_input_review_status': shot.get('input_review_status'),
        'source_training_masks': [p.get('training_mask') for p in points],
        'source_point_statuses': [p.get('status') for p in points],
        'source_rest_confirmed': [p.get('rest_confirmed') for p in points],
        'source_point_kinds': [p.get('kind') for p in points],
        'source_point_times_s': [p.get('time_s') for p in points],
        'source_pixels': [p['pixel'] for p in points],
        'source_canvas': list(CANVAS), 'coordinate_range': [0, 1000],
        'independently_verified': False,
        'label_origin': 'automatic_pipeline',
    }
    return {
        'id': context['id'],
        'conversations': [{'from': 'system', 'value': SYSTEM_PROMPT}, {'from': 'human', 'value': prompt}],
        'images': [context['image']], 'videos': [], 'audios': [],
        'data_source': 'snooker_trajectory',
        'ground_truth': {'points': [[int(math.floor(x / CANVAS[0] * 1000 + .5)),
                                     int(math.floor(y / CANVAS[1] * 1000 + .5))] for x, y in info['source_pixels']]},
        'extra_info': info,
    }


def contained(base, relative):
    path = (base / relative).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ValueError(f'Path escapes source directory: {relative}')
    return path


def export_dataset(root, output, test_fraction=.1, seed='42', quality='complete', split_manifest=None):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    if root == output or root in output.parents:
        raise ValueError('Place the export beside, not inside, the annotation source')
    inventory_bytes = (root / 'inventory.json').read_bytes()
    inventory = json.loads(inventory_bytes)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f'.{output.name}-', dir=output.parent))
    rows, groups, image_groups = [], Counter(), {}
    reasons_count, counts, provenance = Counter(), Counter(), []
    seen_ids = set()
    try:
        (stage / 'audit').mkdir()
        with (stage / 'audit/shots.jsonl').open('w', encoding='utf-8') as audit:
            for job in sorted(inventory['jobs'], key=lambda j: j['id']):
                cfg = job['config']
                visits = contained(root, f'_work/{job["id"]}/visits')
                for routes in sorted(visits.glob('*/events/visit/routes.json')):
                    base = routes.parents[2]
                    stages = base / 'visit_stages.json'
                    if not stages.is_file() or read_json(stages).get('events', {}).get('status') != 'completed':
                        counts['visits_skipped_unfinished'] += 1
                        continue
                    source_bytes = routes.read_bytes()
                    source_hash = digest(source_bytes)
                    shots = json.loads(source_bytes)
                    if not isinstance(shots, list):
                        raise ValueError(f'Expected shot array: {routes}')
                    counts['visits_read'] += 1
                    provenance.append({'file': str(routes.relative_to(root)), 'sha256': source_hash})
                    config_path = base / 'config.json'
                    terminal_id, terminal_error = None, None
                    try:
                        config_bytes = config_path.read_bytes()
                        terminal_id = visit_end(shots, json.loads(config_bytes).get('score_events'))
                        provenance.append({'file': str(config_path.relative_to(root)), 'sha256': digest(config_bytes)})
                    except (OSError, ValueError, TypeError, KeyError) as e:
                        terminal_error = str(e)
                    for shot in shots:
                        counts['shots_seen'] += 1
                        sample_id = f'{job["id"]}/{base.name}/{shot["id"]}'
                        if sample_id in seen_ids:
                            raise ValueError(f'Duplicate shot identity: {sample_id}')
                        seen_ids.add(sample_id)
                        reasons = assess(shot, quality)
                        if terminal_error:
                            reasons.append('visit_end_unresolved')
                        elif shot['id'] == terminal_id:
                            reasons.append('last_shot_of_scoring_visit')
                        context = {'id': sample_id, 'job_id': job['id'], 'visit_id': base.name,
                                   'shot_id': shot['id'], 'source_routes': str(routes.relative_to(root)),
                                   'source_routes_sha256': source_hash, 'quality_policy': quality,
                                   'selection_policy_version': VERSION, 'visit_last_shot_id': terminal_id,
                                   'is_visit_final': shot['id'] == terminal_id if terminal_id else None}
                        if terminal_error:
                            context['visit_end_error'] = terminal_error
                        try:
                            context['frame_key'] = frame_key(cfg)
                        except ValueError as e:
                            reasons.append('unresolved_physical_frame')
                            context['frame_error'] = str(e)
                        if not reasons:
                            src = contained(routes.parent, shot['input_image'])
                            if src.name != 'input.jpg':
                                reasons.append('not_clean_pipeline_input')
                            elif not src.is_file():
                                reasons.append('input_image_not_found')
                            else:
                                data = src.read_bytes()
                                # Decode the same bytes that will be exported, including corruption checks.
                                from io import BytesIO
                                try:
                                    with Image.open(BytesIO(data)) as im:
                                        im.load()
                                        if im.size != CANVAS or im.format != 'JPEG':
                                            reasons.append('source_canvas_or_format_mismatch')
                                except (OSError, ValueError):
                                    reasons.append('invalid_image')
                                if not reasons:
                                    sha = digest(data)
                                    relative = f'images/{sha[:2]}/{sha}.jpg'
                                    dst = stage / relative
                                    dst.parent.mkdir(parents=True, exist_ok=True)
                                    if not dst.exists():
                                        dst.write_bytes(data)
                                    context.update(image=relative, image_sha256=sha)
                                    image_groups.setdefault(sha, set()).add(context['frame_key'])
                                    groups[context['frame_key']] += 1
                                    # Keep only the fields used by make_row, not megabytes of motion evidence.
                                    slim = {k: shot.get(k) for k in ('target_colour', 'ball_class', 'next_colour_after_red',
                                            'next_colour_status', 'cue_points', 'input_time_s', 'strike_time_s',
                                            'training_eligible', 'input_review_status')}
                                    slim['event_route'] = {k: (shot.get('event_route') or {}).get(k, [])
                                                           for k in ('blockers', 'gaps')}
                                    rows.append((slim, context))
                        reasons = sorted(set(reasons))
                        reasons_count.update(reasons)
                        audit.write(json_line({**context, 'included': not reasons, 'reasons': reasons,
                                               'target_colour': shot.get('target_colour'),
                                               'point_count': len(shot.get('cue_points') or []),
                                               'source_training_eligible': shot.get('training_eligible')}))
        frozen = read_json(Path(split_manifest))['assignments'] if split_manifest else None
        assignments = select_splits(groups, test_fraction, str(seed), frozen)
        leaking = [sha for sha, gs in image_groups.items() if len({assignments[g] for g in gs}) > 1]
        if leaking:
            raise ValueError(f'{len(leaking)} identical input images cross train/test frames; resolve grouping before exporting')
        for split in ('train', 'test'):
            with (stage / f'{split}.jsonl').open('w', encoding='utf-8') as out:
                for shot, ctx in rows:
                    if assignments[ctx['frame_key']] == split:
                        out.write(json_line(make_row(shot, ctx, split)))
        report = {'schema_version': VERSION, 'created_at': datetime.now(timezone.utc).isoformat(),
                  'source_inventory_sha256': digest(inventory_bytes), 'quality': quality,
                  **counts, 'shots_exported': len(rows), 'shots_excluded': counts['shots_seen'] - len(rows),
                  'exclusion_reasons_overlapping': dict(reasons_count),
                  'test_fraction_requested': test_fraction, 'seed': str(seed),
                  'mandatory_exclusions': ['missing_event_coordinates', 'last_shot_of_scoring_visit',
                                           'visit_end_unresolved'],
                  'suspicious_flags_are_exclusions': False,
                  'exported_with_source_blockers': sum(bool(s['event_route']['blockers']) for s, _ in rows),
                  'exported_with_observation_gaps': sum(bool(s['event_route']['gaps']) for s, _ in rows),
                  'coordinate_canvas': list(CANVAS), 'coordinate_range': [0, 1000],
                  'labels': 'automatic, not independently verified',
                  'point_count_histogram': dict(Counter(str(len(s['cue_points'])) for s, _ in rows)),
                  'leakage': {'shared_frames': 0, 'shared_image_sha256': 0},
                  'sources': provenance}
        for split in ('train', 'test'):
            report[split] = {'frames': sum(v == split for v in assignments.values()),
                             'shots': sum(groups[g] for g, s in assignments.items() if s == split)}
        report['test_fraction_actual_frames'] = report['test']['frames'] / len(groups)
        write_json(stage / 'manifest.json', report)
        write_json(stage / 'splits.json', {'seed': str(seed), 'test_fraction': test_fraction,
                                          'assignments': assignments})
        for name in ('load_dataset.py', 'README.md', 'data_config.yaml'):
            source = Path(__file__).with_name(name)
            if source.exists():
                shutil.copyfile(source, stage / name)
        with (stage / 'SHA256SUMS').open('w') as checksums:
            for path in sorted(stage.rglob('*')):
                if path.is_file() and path.name != 'SHA256SUMS':
                    checksums.write(f'{digest(path.read_bytes())}  {path.relative_to(stage)}\n')
        stage.rename(output)
        return {k: v for k, v in report.items() if k != 'sources'}
    except BaseException:
        shutil.rmtree(stage)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--test-fraction', type=float, default=.1)
    parser.add_argument('--seed', default='42')
    parser.add_argument('--quality', choices=['complete'], default='complete')
    parser.add_argument('--split-manifest', type=Path)
    args = parser.parse_args()
    print(json.dumps(export_dataset(args.root, args.output, args.test_fraction, args.seed,
                                    args.quality, args.split_manifest), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
