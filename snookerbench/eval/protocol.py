"""Shared prompt/typed-answer contract for training and later inference."""
from functools import lru_cache
import json
import os
from pathlib import Path
import re

from .geometry import trajectory

PROMPT_FILE = Path(__file__).resolve().parents[2] / 'data/prompts/trajectory.txt'
KIND_MAP = {'stationary_start': 'start', 'first_contact': 'first_contact',
            'cushion': 'cushion', 'ball_contact': 'ball_contact',
            'significant_turn': 'turn', 'rest': 'stop'}


@lru_cache(maxsize=8)
def _template(path):
    return Path(path).read_text().strip()


def make_prompt(colour):
    if colour not in {'red', 'yellow', 'green', 'brown', 'blue', 'pink', 'black'}:
        raise ValueError('A labelled ball-on colour is required')
    path = os.environ.get('SNOOKER_PROMPT_FILE', str(PROMPT_FILE))
    return _template(path).replace('{target}', f'a {colour} ball')


def valid_types(types, count):
    return (isinstance(types, list) and len(types) == count and count >= 3
            and types[:2] == ['start', 'first_contact'] and types[-1] == 'stop'
            and all(t in ('cushion', 'ball_contact', 'turn') for t in types[2:-1]))


def reference_types(info, count):
    kinds = info.get('source_point_kinds', [])
    types = [KIND_MAP.get(k) for k in kinds]
    return types if valid_types(types, count) else None


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key')
        result[key] = value
    return result


def parse_answer(content):
    """Strict final JSON block; reasoning is removed by the native parser first."""
    match = re.fullmatch(r'\s*<answer>\s*(.*?)\s*</answer>\s*', content, flags=re.DOTALL)
    if not match:
        return None
    try:
        value = json.loads(match.group(1), object_pairs_hook=_unique_object)
    except (ValueError, TypeError):
        return None
    if not isinstance(value, dict) or set(value) != {'points', 'point_types'}:
        return None
    points = trajectory(value)
    if points is None or not valid_types(value['point_types'], len(points)):
        return None
    return value
