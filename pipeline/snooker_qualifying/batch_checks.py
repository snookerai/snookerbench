"""Cheap, model-free guards shared by detection and batch preflight."""
import math
import re
from pathlib import Path


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def normalized_windows(windows):
    if not isinstance(windows, list) or not windows:
        raise ValueError('At least one audited source window is required')
    result = []
    for pair in windows:
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                or not all(number(t) for t in pair) or not 0 <= pair[0] < pair[1]):
            raise ValueError(f'Invalid source window: {pair!r}')
    for lo, hi in sorted(windows):
        # Match the source decoder's inclusive PTS tolerance at touching windows.
        if result and lo <= result[-1][1] + 2e-6:
            result[-1][1] = max(result[-1][1], hi)
        else:
            result.append([lo, hi])
    return result


def detection_roi(quad, field=None):
    if (len(quad) != 4 or any(len(p) != 2 or not all(number(x) for x in p) for p in quad)
            or any(not 0 <= x < 1920 or not 0 <= y < 1080 for x, y in quad)):
        raise ValueError('table_corners must contain four finite 1920x1080 coordinates')
    cross = []
    for i in range(4):
        a, b, c = quad[i], quad[(i+1) % 4], quad[(i+2) % 4]
        cross.append((b[0]-a[0])*(c[1]-b[1])-(b[1]-a[1])*(c[0]-b[0]))
    if not (all(v > 0 for v in cross) or all(v < 0 for v in cross)):
        raise ValueError('table_corners must form an ordered convex quadrilateral')
    x0 = max(0, int(min(p[0] for p in quad))-50)
    y0 = max(0, int(min(p[1] for p in quad))-50)
    if field is not None:
        y0 -= y0 % 2  # Preserve top/bottom parity in ORIGINAL scanline coordinates.
    return [x0, y0, min(1920, int(max(p[0] for p in quad))+50),
            min(1080, int(max(p[1] for p in quad))+50)]


def check_config(config, require_files=True):
    if config.get('score_audit', {}).get('approved_for_window_processing') is not True:
        raise ValueError('Score windows need explicit boolean approval')
    normalized_windows(config.get('windows'))
    detection_roi(config.get('table_corners', []))
    gate = config.get('view_min_iou')
    if not number(gate) or not 0 < gate <= 1:
        raise ValueError('A calibrated view_min_iou in (0, 1] is required')
    if require_files:
        for key in ('source', 'ball_model'):
            if not config.get(key) or not Path(config[key]).is_file():
                raise ValueError(f'Missing {key}: {config.get(key)!r}')


def shot_ordinal(identifier):
    match = re.fullmatch(r'shot-(\d+)', identifier or '')
    return int(match[1]) if match else None


def terminal_search_end(shot, shots, rows, route):
    """Never use score-update time as an invented next-strike boundary.

    The supplied shots are the full ordered visit, not a filtered review subset.
    If next onset is unknown, only existing track evidence may be inspected.
    """
    if not rows:
        raise ValueError('Empty detection cache')
    ordered = list(shots)
    index = next(i for i, s in enumerate(ordered) if s['id'] == shot['id'])
    end = rows[-1]['time_s'] + .001
    if index + 1 < len(ordered):
        nxt = ordered[index+1]
        strike = nxt.get('strike_time_s')
        if number(strike):
            end = min(end, strike - .4)
        else:
            accepted = route.get('accepted_observations', [])
            end = min(end, accepted[-1]['time_s'] + .001 if accepted else 0)
    return end
