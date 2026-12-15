#!/usr/bin/env python3
"""Binary DINO reference matching. Never writes annotation_state or trains a model."""
import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path
import tempfile
import time

import numpy as np


def normalized(values):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
        raise ValueError('embeddings must be a nonempty finite matrix')
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if (norms < 1e-12).any():
        raise ValueError('zero embedding')
    return values / norms


def frame_scores(values, references, positive):
    positive = np.asarray(positive, dtype=bool)
    if len(positive) != len(references) or not positive.any() or positive.all():
        raise ValueError('need distinct positive and negative human references')
    similarity = normalized(values) @ normalized(references).T
    return similarity[:, positive].max(axis=1) - similarity[:, ~positive].max(axis=1)


def table_footprint(path):
    """Independent coarse green-cloth footprint, not a learned label."""
    import cv2
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f'unreadable reference/evidence image: {path}')
    image = cv2.resize(image, (320, 180), interpolation=cv2.INTER_AREA).astype(float)
    b, g, r = image[:, :, 0], image[:, :, 1], image[:, :, 2]
    mask = ((g > 45) & (g > r * 1.35) & (g > b * 1.25)).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return None
    component = stats[1:][np.argmax(stats[1:, cv2.CC_STAT_AREA])]
    left, top, width, height, area = component
    if area < 180 * 320 * 0.05:
        return None
    return [left / 320, top / 180, (left + width) / 320, (top + height) / 180]


def geometry_matches(footprint, references, tolerance=0.06):
    # Fixed normalized tolerance; not fitted against validation outcomes.
    if footprint is None or not references:
        return False
    return bool(np.min(np.max(np.abs(np.asarray(references) - footprint), axis=1)) <= tolerance)


def scene_decision(scores, review_margin=0.02):
    scores = np.asarray(scores, dtype=float)
    if not len(scores) or not np.isfinite(scores).all():
        raise ValueError('missing or nonfinite frame scores')
    positives = np.flatnonzero(scores > 0).tolist()
    contains = bool(positives)
    mixed = contains and len(positives) < len(scores)
    majority = len(positives) * 3 >= len(scores) * 2
    uncertain = bool((np.abs(scores) <= review_margin).any())
    label = 'standard_overhead' if majority else ('needs_review' if contains or uncertain else 'nonstandard')
    return dict(label=label, contains_standard=contains, mixed=mixed,
                positive_samples=positives, positive_fraction=len(positives) / len(scores),
                needs_review=uncertain or (contains and not majority))


def merge_dense(sparse, dense):
    result = dict(sparse)
    result['contains_standard'] |= dense['contains_standard']
    result['mixed'] |= dense['mixed'] or (
        result['contains_standard'] and
        (sparse['positive_fraction'] < 1 or dense['positive_fraction'] < 1))
    result['needs_review'] |= dense['needs_review'] or dense['label'] != sparse['label']
    return result


def human_truth(row):
    if (row.get('last_source') == 'human' and row.get('review_status') in
            {'human_labeled', 'vlm_accepted', 'vlm_corrected'} and row.get('final_label')):
        return row['final_label'] == 'category-3'
    return None


def evaluate(state, predictions, context, end=None):
    result = dict(n=0, actual_positive=0, tp=0, fp=0, fn=0, tn=0, missing=[], unresolved=[], errors=[])
    for sid, row in state['scenes'].items():
        if sid in context or 'category-8' in row.get('auxiliary_labels', []):
            continue
        if end is not None and int(sid.split('-')[1]) > end:
            continue
        truth = human_truth(row)
        if truth is None:
            continue
        result['n'] += 1
        result['actual_positive'] += int(truth)
        prediction = predictions.get(sid)
        if prediction is None:
            result['missing'].append(sid)
            continue
        if prediction['label'] == 'needs_review':
            result['unresolved'].append(sid)
            continue
        positive = prediction['label'] == 'standard_overhead'
        key = 'tp' if positive and truth else 'fp' if positive else 'fn' if truth else 'tn'
        result[key] += 1
        if key in {'fp', 'fn'}:
            result['errors'].append(dict(scene=sid, kind=key))
    result['accuracy'] = (result['tp'] + result['tn']) / result['n'] if result['n'] else None
    result['precision'] = result['tp'] / (result['tp'] + result['fp']) if result['tp'] + result['fp'] else None
    result['recall'] = result['tp'] / result['actual_positive'] if result['actual_positive'] else None
    return result


def collect(rows, directory):
    directory = Path(directory)
    for row in rows:
        if row['label'] != 'standard_overhead' and not row.get('contains_standard') and not row['needs_review']:
            continue
        source = Path(row['clip_path']).resolve(strict=True)
        sid = row['scene']
        if not sid.startswith('scene-') or not sid[6:].isdigit():
            raise ValueError('unsafe scene identifier')
        group = ('needs_review' if row['needs_review'] or row['replay'] else
                 'mixed' if row['mixed'] else 'sampled_pure')
        target = directory / group / (sid + source.suffix)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink() and target.resolve() == source:
            continue
        # Never overwrite an existing file or link.
        target.symlink_to(source)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(temporary, path)


def decode_complete(decoded, estimated, confirmed=None):
    if confirmed is not None:
        return decoded == confirmed
    return estimated > 0 and decoded == estimated


def validate_interval(interval):
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError('dense interval must be finite and positive')


def scan_clip(path, interval, backend, batch_size=32):
    """Sequentially decode a clip; sample at an interval, not only three points."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f'cannot open {path}')
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0:
        cap.release()
        raise ValueError(f'invalid FPS: {path}')
    times, vectors, batch = [], [], []
    next_time, number = 0.0, 0
    try:
        with tempfile.TemporaryDirectory(prefix='snooker-overhead-') as temporary:
            def flush():
                if batch:
                    encoded = backend.encode(batch)
                    if len(encoded) != len(batch) or not np.isfinite(encoded).all():
                        raise ValueError('invalid dense embeddings')
                    vectors.extend(encoded)
                    batch.clear()
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                timestamp = number / fps
                number += 1
                if timestamp + 1e-6 < next_time:
                    continue
                next_time += interval
                file = Path(temporary) / f'{len(batch):03d}.jpg'
                # Existing feature frames are 640x360 JPEGs. Keep the same aspect.
                height, width = image.shape[:2]
                image = cv2.resize(image, (640, round(height * 640 / width)), interpolation=cv2.INTER_AREA)
                if not cv2.imwrite(str(file), image):
                    raise ValueError('could not write temporary frame')
                batch.append(file)
                times.append(timestamp)
                if len(batch) >= batch_size:
                    flush()
            flush()
            if not times:
                raise ValueError(f'empty clip: {path}')
            expected = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            if not decode_complete(number, expected):
                # MKV duration*FPS estimates can overcount. Independently decode
                # with ffprobe before treating this as missing frames.
                probe = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                    '-count_frames', '-show_entries', 'stream=nb_read_frames', '-of', 'json', str(path)],
                    capture_output=True, text=True, check=True, timeout=300)
                if probe.stderr.strip():
                    raise ValueError(f'ffprobe decode errors: {path}: {probe.stderr[:500]}')
                confirmed = int(json.loads(probe.stdout)['streams'][0]['nb_read_frames'])
                if not decode_complete(number, expected, confirmed):
                    raise ValueError(f'early decode end {number}/{confirmed} actual frames: {path}')
    finally:
        cap.release()
    return np.asarray(times), np.asarray(vectors)


def run(args):
    started = time.time()
    state_path = args.state.resolve()
    inputs = {name: digest(path) for name, path in {
        'state': state_path, 'scope': args.scope, 'frame_embeddings': args.features / 'frame_embeddings.npz',
        'frame_manifest': args.frame_manifest, 'script': Path(__file__)}.items()}
    config = dict(inputs=inputs, dense_interval=args.dense_interval,
                  model=str(args.model.resolve()) if args.model else None,
                  majority_fraction='2/3', review_margin=0.02,
                  geometry_audit=getattr(args, 'geometry_audit', False))
    if args.dense_interval is not None:
        validate_interval(args.dense_interval)
        if args.model is None:
            raise ValueError('positive dense interval and model path required')
        config['model_weights_sha256'] = digest(args.model / 'model.safetensors')
        from snooker_view_classifier import model_backend
        config['encoder_sha256'] = digest(model_backend.__file__)
        config['model_config_sha256'] = digest(args.model / 'config.json')
        config['preprocessor_sha256'] = digest(args.model / 'preprocessor_config.json')
    args.output.mkdir(parents=True, exist_ok=True)
    frozen = args.output / 'config.json'
    if frozen.exists():
        if not args.resume or json.loads(frozen.read_text()) != config:
            raise ValueError('output exists or input/config changed; use a fresh output directory')
    elif any(args.output.iterdir()):
        raise ValueError('output is not empty')
    else:
        write_json(frozen, config)
    args.owns_output = True
    state = json.loads(state_path.read_text())
    write_json(args.output / 'state_snapshot.json', state)
    context = list(json.loads(args.scope.read_text())['context'])
    if len(set(context)) != len(context):
        raise ValueError('duplicate context')
    for sid in context:
        row = state['scenes'][sid]
        if human_truth(row) is None or 'category-8' in row.get('auxiliary_labels', []):
            raise ValueError('context must be reviewed, non-replay human truth')
    x = np.load(args.features / 'frame_embeddings.npz', allow_pickle=False)
    ids, values = x['ids'].tolist(), x['embeddings']
    if len(ids) != len(set(ids)) or len(ids) != len(values):
        raise ValueError('invalid or duplicate feature IDs')
    groups = {}
    for index, fid in enumerate(ids):
        groups.setdefault(fid.split('__')[0], []).append(index)
    if set(groups) != set(state['scenes']) or any(len(rows) != 3 for rows in groups.values()):
        raise ValueError('feature coverage is not exactly three frames per scene')
    reference_rows = [i for i, fid in enumerate(ids) if fid.split('__')[0] in context]
    references = values[reference_rows]
    positive = [human_truth(state['scenes'][ids[i].split('__')[0]]) for i in reference_rows]
    scores = frame_scores(values, references, positive)
    write_json(args.output / 'references.json', {
        'scenes': {sid: state['scenes'][sid]['final_label'] for sid in context},
        'frame_ids': [ids[i] for i in reference_rows],
        'positive_scenes': sum(human_truth(state['scenes'][sid]) for sid in context),
        'training': 'none; nearest human reference, frozen DINO embeddings'})
    with args.frame_manifest.open() as handle:
        manifest = {f"{r['scene']}__{Path(r['frame_path']).stem}": r
                    for r in csv.DictReader(handle)}
    if set(ids) - set(manifest):
        raise ValueError('feature frame IDs missing from frame manifest')
    geometry_references = []
    if config['geometry_audit']:
        for i in reference_rows:
            if human_truth(state['scenes'][ids[i].split('__')[0]]):
                footprint = table_footprint(manifest[ids[i]]['frame_path'])
                if footprint is not None:
                    geometry_references.append(footprint)
        if not geometry_references:
            raise ValueError('no table geometry in positive context')
        write_json(args.output / 'geometry_references.json', geometry_references)
    cache = args.output / 'dense_cache'
    backend = None
    if args.dense_interval is not None:
        from snooker_view_classifier.model_backend import DinoBackend
        backend = DinoBackend(args.model)
        cache.mkdir(exist_ok=True)
    rows, predictions = [], {}
    write_json(args.output / 'run.json', {'status': 'running', 'total': len(groups), 'completed': 0})
    for number, (sid, indexes) in enumerate(sorted(groups.items()), 1):
        clip = Path(state['scenes'][sid]['clip_path']).resolve(strict=True)
        decision = scene_decision(scores[indexes])
        evidence = [{'frame_id': ids[i], 'timestamp': float(manifest[ids[i]]['timestamp']),
                     'delta': float(scores[i]), 'frame_path': manifest[ids[i]]['frame_path']}
                    for i in indexes]
        geometry_warning = False
        if config['geometry_audit']:
            for sample in evidence:
                if sample['delta'] > 0:
                    sample['table_footprint'] = table_footprint(sample['frame_path'])
                    sample['geometry_match'] = geometry_matches(sample['table_footprint'], geometry_references)
                    geometry_warning |= not sample['geometry_match']
        dense = None
        if backend is not None:
            saved = cache / f'{sid}.npz'
            stat = clip.stat()
            signature = f'{clip}:{stat.st_size}:{stat.st_mtime_ns}'
            if saved.exists():
                loaded = np.load(saved, allow_pickle=False)
                if loaded['signature'].item() != signature:
                    raise ValueError(f'clip changed: {sid}')
                times, vectors = loaded['timestamps'], loaded['embeddings']
            else:
                times, vectors = scan_clip(clip, args.dense_interval, backend)
                partial = saved.with_suffix('.partial.npz')
                np.savez_compressed(partial, timestamps=times, embeddings=vectors, signature=signature)
                os.replace(partial, saved)
            dense_scores = frame_scores(vectors, references, positive)
            dense = scene_decision(dense_scores)
            dense['samples'] = [{'timestamp': float(t), 'delta': float(d)} for t, d in zip(times, dense_scores)]
            # Main label retains the user's three-frame 2/3 rule. Dense evidence
            # catches additional cuts/positives and sends conflicts to review.
            decision = merge_dense(decision, dense)
        replay = 'category-8' in state['scenes'][sid].get('auxiliary_labels', [])
        truth = human_truth(state['scenes'][sid])
        conflict = truth is not None and ((decision['label'] == 'standard_overhead') != truth)
        row = dict(scene=sid, **decision, clip_path=str(clip), replay=replay,
                   human_label=state['scenes'][sid].get('human_label'), human_conflict=conflict,
                   context=sid in context, evidence=evidence, dense=dense,
                   geometry_warning=geometry_warning)
        row['needs_review'] |= replay or conflict or geometry_warning
        rows.append(row)
        predictions[sid] = row
        if number % 25 == 0 or number == len(groups):
            write_json(args.output / 'run.json', {'status': 'running', 'total': len(groups), 'completed': number,
                                                 'elapsed_seconds': round(time.time() - started, 1)})
            print(f'{number}/{len(groups)} elapsed={time.time()-started:.1f}s', flush=True)
    write_json(args.output / 'predictions.json', rows)
    fields = ['scene', 'label', 'contains_standard', 'mixed', 'needs_review', 'replay', 'human_conflict',
              'positive_fraction', 'context', 'geometry_warning', 'clip_path']
    with (args.output / 'labels.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    evaluation = {'first250': evaluate(state, predictions, set(context), 250),
                  'all_reviewed': evaluate(state, predictions, set(context))}
    write_json(args.output / 'evaluation.json', evaluation)
    collect(rows, args.output / 'collection')
    counts = {label: sum(r['label'] == label for r in rows)
              for label in ['standard_overhead', 'nonstandard', 'needs_review']}
    write_json(args.output / 'run.json', dict(status='complete', total=len(rows), completed=len(rows),
               counts=counts, mixed=sum(r['mixed'] for r in rows),
               needs_review=sum(r['needs_review'] for r in rows),
               elapsed_seconds=round(time.time() - started, 1), evaluation=evaluation))
    print(json.dumps(evaluation, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', required=True, type=Path)
    parser.add_argument('--scope', required=True, type=Path)
    parser.add_argument('--features', required=True, type=Path)
    parser.add_argument('--frame-manifest', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--dense-interval', type=float)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--geometry-audit', action='store_true')
    args = parser.parse_args()
    try:
        run(args)
    except Exception as exc:
        if getattr(args, 'owns_output', False):
            write_json(args.output / 'failure.json', {'error': str(exc), 'time': time.time()})
            prior = json.loads((args.output / 'run.json').read_text()) if (args.output / 'run.json').exists() else {}
            write_json(args.output / 'run.json', {**prior, 'status': 'failed', 'error': str(exc)})
        raise


if __name__ == '__main__':
    main()
