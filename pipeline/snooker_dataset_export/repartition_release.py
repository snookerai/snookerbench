#!/usr/bin/env python3
"""Version an existing export with physically separate whole-frame splits."""
import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from snookerbench.eval.protocol import reference_types  # noqa: E402
from snookerbench.eval.geometry import annotation_error  # noqa: E402


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def repartition(source, output, evaluation_frames, policy, prompt_template=None):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists() or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError('New release must be a new independent directory')
    if policy not in {'all_other_frames', 'keep_original'}:
        raise ValueError('An explicit train/test allocation policy is required')
    q = source / 'qualifying'
    records, original_frames = [], {'train': set(), 'test': set()}
    for split in ('train', 'test'):
        for line in (q / f'{split}.jsonl').read_text().splitlines():
            row = json.loads(line)
            if row['extra_info']['split'] != split:
                raise ValueError('Original split tag mismatch')
            original_frames[split].add(row['extra_info']['frame_key'])
            records.append(row)
    if original_frames['train'] & original_frames['test']:
        raise ValueError('Original release has cross-split physical frames')
    evaluation_frames = set(evaluation_frames)
    if not evaluation_frames or not evaluation_frames <= original_frames['test']:
        raise ValueError('Evaluation frames must come entirely from the original held-out set')
    if len({r['id'] for r in records}) != len(records):
        raise ValueError('Duplicate source sample ID')
    groups = defaultdict(list)
    for row in records:
        info = row['extra_info']
        if annotation_error(row['ground_truth'], info) or info.get('is_visit_final') is not False:
            raise ValueError('Source row violates the complete, non-final trajectory contract')
        types = reference_types(info, len(row['ground_truth']['points']))
        if types is None:
            raise ValueError('Unresolved point semantics')
        image = (q / row['images'][0]).resolve()
        if not image.is_relative_to(q.resolve()) or sha(image) != info['image_sha256']:
            raise ValueError('Source image checksum mismatch')
        target = ('test' if info['frame_key'] in evaluation_frames else 'train') if policy == 'all_other_frames' else info['split']
        result = copy.deepcopy(row)
        result['extra_info'].update(original_release_split=info['split'], split=target, release_version=2)
        result['ground_truth']['point_types'] = types
        name = hashlib.sha256(row['id'].encode()).hexdigest()[:20] + '.jpg'
        result['images'] = ['images/' + name]
        groups[target].append((result, image))
    frames = {s: {r['extra_info']['frame_key'] for r, _ in groups[s]} for s in ('train', 'test')}
    ids = {s: {r['id'] for r, _ in groups[s]} for s in groups}
    hashes = {s: {r['extra_info']['image_sha256'] for r, _ in groups[s]} for s in groups}
    overlap = dict(frames=len(frames['train'] & frames['test']), ids=len(ids['train'] & ids['test']),
                   image_sha256=len(hashes['train'] & hashes['test']))
    if any(overlap.values()):
        raise ValueError(f'Cross-split leakage: {overlap}')
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.' + output.name + '-', dir=output.parent))
    try:
        for split in ('train', 'test'):
            folder = stage / 'qualifying' / split
            (folder / 'images').mkdir(parents=True)
            rows = []
            for row, image in sorted(groups[split], key=lambda pair: pair[0]['id']):
                target = folder / row['images'][0]
                if target.exists():
                    raise ValueError('Image filename collision')
                shutil.copyfile(image, target)
                if sha(target) != row['extra_info']['image_sha256']:
                    raise ValueError('Copied image checksum mismatch')
                rows.append(row)
            (folder / 'data.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n' for r in rows))
        manifest = dict(release_version=2, source_release=str(source), policy=policy,
                        source_train_manifest_sha256=sha(q / 'train.jsonl'), source_test_manifest_sha256=sha(q / 'test.jsonl'),
                        counts={s: len(groups[s]) for s in ('train', 'test')},
                        frames={s: len(frames[s]) for s in ('train', 'test')}, overlap=overlap,
                        evaluation_frames=sorted(evaluation_frames), evaluation_samples=sum(r['extra_info']['frame_key'] in evaluation_frames for r in records),
                        raw_conversations_preserved=True, typed_reference_added=True,
                        source_images_unchanged=True, current_checkpoint_trained_on_original_release=True)
        write(stage / 'qualifying/manifest.json', manifest)
        write(stage / 'qualifying/splits.json', {f: s for s in ('train', 'test') for f in sorted(frames[s])})
        write(stage / 'qualifying/evaluation_frame_keys.json', sorted(evaluation_frames))
        if prompt_template:
            shutil.copyfile(prompt_template, stage / 'prompt_template.txt')
            manifest['effective_training_prompt_sha256'] = sha(stage / 'prompt_template.txt')
            write(stage / 'qualifying/manifest.json', manifest)
        tool_dir = stage / 'tools'
        tool_dir.mkdir()
        shutil.copyfile(Path(__file__), tool_dir / 'repartition_release.py')
        loader = Path(__file__).with_name('load_dataset.py')
        if loader.exists():
            shutil.copyfile(loader, tool_dir / 'load_dataset.py')
        protocol_dir = tool_dir / 'protocol'
        protocol_dir.mkdir()
        (protocol_dir / '__init__.py').write_text('')
        for module in (sys.modules[reference_types.__module__], sys.modules[annotation_error.__module__]):
            shutil.copyfile(module.__file__, protocol_dir / Path(module.__file__).name)
        (stage / 'README.md').write_text(
            '# 2026 WST trajectory data, version 2\n\n'
            f'Train: {manifest["counts"]["train"]} shots / {manifest["frames"]["train"]} whole physical frames. '
            f'Test: {manifest["counts"]["test"]} shots / {manifest["frames"]["test"]} whole physical frames.\n\n'
            'Load qualifying/train/data.jsonl and qualifying/test/data.jsonl. Images are relative to each JSONL. '
            'Train and test have separate image folders; frame, sample-ID and image-SHA256 overlap are zero.\n\n'
            'All eligible annotations from each assigned frame stay together. Existing missing-point and visit-final exclusions remain in force; '
            'uncertainty flags are preserved. Ordered points and point_types use the existing 0–1000 trajectory contract.\n\n'
            'Original source conversations remain loadable by the existing export loader. For the current trained policy, '
            'use xpoints.datasets.snooker.SnookerDataset: it replaces them with the canonical target-colour prompt '
            'and native thinking, exactly as during the completed training run. prompt_template.txt records that effective prompt. '
            'Do not confuse raw source conversation text with the adapter-produced model input.\n\n'
            'No new licence to source broadcast images is asserted. Original images and annotations are not rewritten.\n')
        (stage / 'data_config.yaml').write_text(
            'data:\n  custom_cls:\n    path: pkg://xpoints.datasets.snooker\n    name: SnookerDataset\n'
            '  train_files:\n    - /absolute/path/to/release/qualifying/train/data.jsonl\n  val_files: []\n'
            '  apply_chat_template_kwargs:\n    enable_thinking: true\n  max_pixels: 1048576\n  min_pixels: 65536\n')
        files = sorted(p for p in stage.rglob('*') if p.is_file())
        (stage / 'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(stage)}\n' for p in files))
        stage.rename(output)
        return manifest
    except BaseException:
        shutil.rmtree(stage)
        raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--evaluation-frames', type=Path, required=True)
    p.add_argument('--policy', choices=['all_other_frames', 'keep_original'], required=True)
    p.add_argument('--prompt-template', type=Path)
    a = p.parse_args()
    print(json.dumps(repartition(a.source, a.output, json.loads(a.evaluation_frames.read_text()), a.policy, a.prompt_template), ensure_ascii=False, indent=2))
