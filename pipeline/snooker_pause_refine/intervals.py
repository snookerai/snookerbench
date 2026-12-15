"""Interval subtraction for single-game segments (pure Python, no I/O)."""


def subtract_games(games, exclusions):
    """Keep independent pieces. Never concatenate across an excluded interval."""
    output = []
    for g in games:
        start, end = g['start_seconds'], g['end_seconds']
        cursor = start
        pieces = []
        for r in exclusions:
            a, b = max(start, r['start_seconds']), min(end, r['end_seconds'])
            if a >= b:
                continue
            if cursor < a:
                pieces.append((cursor, a))
            cursor = max(cursor, b)
        if cursor < end:
            pieces.append((cursor, end))
        for i, (a, b) in enumerate(pieces):
            if b - a < .08:
                raise ValueError('切点会留下不足0.08秒的小片段，请调整边界')
            part = chr(97 + i) if len(pieces) > 1 else ''
            output.append(dict(g, start_seconds=a, end_seconds=b,
                               segment_id=f"frame-{g['frame_number']:04d}" + ('-' + part if part else ''),
                               part=part.upper(), reuse=a == start and b == end))
    if not output:
        raise ValueError('不能剔除当前视频的全部比赛区间')
    return output
