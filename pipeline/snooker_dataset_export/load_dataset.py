#!/usr/bin/env python3
"""Portable, lazy JSONL loading; no fixed-length tensors, padding, or reward."""
from __future__ import annotations

import argparse
from collections import Counter
import dataclasses
import json
from pathlib import Path
import sys


def validate_row(row, base):
    points = row.get('ground_truth', {}).get('points')
    if not isinstance(points, list) or len(points) < 3:
        raise ValueError('Expected at least three ordered trajectory points')
    for xy in points:
        if not isinstance(xy, list) or len(xy) != 2 or any(type(x) is not int or not 0 <= x <= 1000 for x in xy):
            raise ValueError('Expected integer [x, y] coordinates in [0, 1000]')
    turns = row.get('conversations', [])
    if [t.get('from') for t in turns] != ['system', 'human']:
        raise ValueError('RL input must contain system and human turns only, without the answer')
    if turns[1]['value'].count('<image>') != 1 or len(row.get('images', [])) != 1:
        raise ValueError('Expected exactly one pre-shot image')
    if row.get('data_source') != 'snooker_trajectory':
        raise ValueError('Unexpected dataset identity')
    info = row.get('extra_info', {})
    if info.get('selection_policy_version') != 3 or info.get('is_visit_final') is not False:
        raise ValueError('Requires export policy v3: complete points, non-final scoring stroke; suspicious flags retained')
    if not info.get('visit_last_shot_id') or info.get('shot_id') == info['visit_last_shot_id']:
        raise ValueError('Missing visit-end evidence or a forbidden visit-final shot')
    relative = Path(row['images'][0])
    path = (base / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(base.resolve()) or not path.is_file():
        raise ValueError(f'Missing or nonportable image: {relative}')
    return path


def iter_samples(jsonl_path):
    """Resolve paths against the JSONL, never against the caller's working dir."""
    path = Path(jsonl_path).resolve()
    with path.open(encoding='utf-8') as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                image = validate_row(row, path.parent)
                yield {**row, 'images': [str(image)]}
            except (ValueError, KeyError, TypeError) as e:
                raise ValueError(f'{path}:{line_no}: {e}') from e


def check(jsonl_path, framework=None):
    """Optionally validate against XPoints' actual ShareGPT parser on its host."""
    rows = list(iter_samples(jsonl_path))
    report = {'samples': len(rows), 'point_counts': dict(Counter(str(len(r['ground_truth']['points'])) for r in rows))}
    if framework:
        sys.path.insert(0, str(Path(framework).resolve()))
        from point_cycle.datasets.sharegpt_utils import ShareGPTMessageDataset
        dataset = ShareGPTMessageDataset(str(Path(jsonl_path).resolve()))
        if len(dataset) != len(rows):
            raise ValueError('Framework row count mismatch')
        for i, expected in enumerate(rows):
            actual = dataset[i]
            if dataclasses.is_dataclass(actual):
                actual = dataclasses.asdict(actual)
            if actual['ground_truth'] != expected['ground_truth']:
                raise ValueError(f'Framework changed the variable-length ground truth at row {i}')
            if actual['data_source'] != expected['data_source']:
                raise ValueError(f'Framework changed data_source at row {i}')
            if actual['images'] != expected['images']:
                raise ValueError(f'Framework resolved a different image path at row {i}')
            if any(m['role'] == 'assistant' for m in actual['messages']):
                raise ValueError('Assistant answer leaked into generation input')
        report['xpoints_sharegpt_parser'] = 'passed'
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jsonl', type=Path)
    parser.add_argument('--framework', type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.jsonl, args.framework), ensure_ascii=False, indent=2))
