#!/usr/bin/env python3
"""Export a portable ModelScope release without touching source annotations."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from export_dataset import export_dataset, write_json
from load_dataset import check


def prepare(root, output, split_manifest=None):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    root = Path(root).resolve()
    if output == root or root in output.parents:
        raise ValueError('Release must be outside annotation source')
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f'.{output.name}-', dir=output.parent))
    try:
        report = export_dataset(root, stage / 'qualifying', split_manifest=split_manifest)
        validation = {split: check(stage / 'qualifying' / f'{split}.jsonl')
                      for split in ('train', 'test')}
        write_json(stage / 'validation.json', validation)
        code = stage / 'tools'
        code.mkdir()
        for name in ('export_dataset.py', 'prepare_release.py', 'load_dataset.py',
                     'README.md', 'data_config.yaml'):
            shutil.copyfile(Path(__file__).with_name(name), code / name)
        (stage / 'README.md').write_text('''# 2026 WST annotation data

## Qualifying / 资格赛

Pre-shot full-frame JPEG images and variable-length ordered cue-ball trajectories.
Automatic annotations; uncertainty flags remain attached to located samples.
No raw videos, detection caches, model weights, or credentials are included.

- Load `qualifying/train.jsonl` for training and keep `qualifying/test.jsonl` held out.
- About 10% of eligible physical frames are test frames; A/B clips of the same frame stay together.
- Excludes any missing trajectory point and the last stroke of every scoring visit.
- Includes uncertain samples when every point is located.
- Each input has system/human conversations and one clean pre-shot image.
- Prompts identify red/colour targets from existing labels.
- `ground_truth.points` is an ordered list of at least three [x,y] pairs in 0–1000 coordinates.
- P1: initial cue-ball centre; P2: cue-ball centre at first target contact;
  subsequent points: ordered cushion/contact/turn events and endpoint.
- Original pixels, timestamps, quality flags and provenance are in `extra_info`.
- JSONL image paths are relative to `qualifying/`; keep the directory layout intact.

```python
import sys
sys.path.insert(0, '/path/to/2026-wst-annotation_data/qualifying')
from load_dataset import iter_samples
for row in iter_samples('/path/to/2026-wst-annotation_data/qualifying/train.jsonl'):
    image_path = row['images'][0]
    prompt = row['conversations']
    reference = row['ground_truth']['points']
```

The XPoints ShareGPT/RLVR data-loading configuration is in `qualifying/data_config.yaml`.
This release supplies data loading and reference trajectories, not a reward function or training entry point.
See `qualifying/manifest.json`, `qualifying/splits.json`, and `qualifying/audit/shots.jsonl`
for counts, frozen frame splits, and exclusions. Re-export with `tools/prepare_release.py`.
No new license to the source broadcast imagery is asserted by this release.
''', encoding='utf-8')
        files = sorted(p for p in stage.rglob('*') if p.is_file())
        with (stage / 'SHA256SUMS').open('w') as out:
            for path in files:
                out.write(f'{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(stage)}\n')
        size = sum(p.stat().st_size for p in stage.rglob('*') if p.is_file())
        stage.rename(output)
        return {'output': str(output), 'bytes': size, 'validation': validation,
                'summary': report}
    except BaseException:
        shutil.rmtree(stage)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split-manifest', type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.root, args.output, args.split_manifest), ensure_ascii=False, indent=2))
