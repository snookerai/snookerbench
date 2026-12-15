"""Canonical trajectory contract and deterministic geometry; no model dependencies."""
from __future__ import annotations

import json
import math
from numbers import Real


def trajectory(value):
    """Validate the entire sequence. Never drop a point and silently renumber P2."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            return None
    if not isinstance(value, dict) or not isinstance(value.get("points"), (list, tuple)):
        return None
    points = value["points"]
    if not 3 <= len(points) <= 64:
        return None
    valid = value.get("point_valid")
    if valid is not None and (not isinstance(valid, (list, tuple)) or len(valid) != len(points) or any(v is not True for v in valid)):
        return None
    result = []
    for p in points:
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            return None
        if any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v)
               or not 0 <= v <= 1000 for v in p):
            return None
        result.append((float(p[0]), float(p[1])))
    return result


def annotation_error(ground_truth, info):
    points = trajectory(ground_truth)
    if points is None:
        return "invalid_or_missing_points"
    if info is not None and not isinstance(info, dict):
        return "invalid_metadata"
    info = info or {}
    if info.get("coordinate_range", [0, 1000]) != [0, 1000] or info.get("coordinate_scale", 1000) != 1000:
        return "coordinate_scale"
    if info.get("is_visit_final") is True:
        return "visit_final"
    statuses = info.get("source_point_statuses")
    if statuses is not None:
        if not isinstance(statuses, (list, tuple)) or len(statuses) != len(points):
            return "status_length"
        if any(s is None or any(word in str(s).lower() for word in
                              ("unlocated", "unlocalized", "unresolved", "missing", "invalid")) for s in statuses):
            return "unlocated_point"
    # Review flags and source_training_masks describe human approval, not missing coordinates.
    return None


def resample(points, count=128):
    """Uniform arc length, both endpoints included; repeated vertices are harmless."""
    if not isinstance(count, int) or not 2 <= count <= 1024:
        raise ValueError("resample count must be an integer in [2,1024]")
    lengths = [0.0]
    for a, b in zip(points, points[1:]):
        lengths.append(lengths[-1] + math.dist(a, b))
    if lengths[-1] == 0:
        return [points[0]] * count
    result, j = [], 1
    for i in range(count):
        distance = lengths[-1] * i / (count - 1)
        while j < len(points) - 1 and lengths[j] <= distance:
            j += 1
        segment = lengths[j] - lengths[j - 1]
        t = (distance - lengths[j - 1]) / segment if segment else 0.0
        result.append(tuple(a + t * (b - a) for a, b in zip(points[j - 1], points[j])))
    result[0], result[-1] = points[0], points[-1]
    return result


def discrete_frechet(a, b):
    """O(len(a)*len(b)) time and O(len(b)) memory, retaining route order."""
    previous = [float("inf")] * len(b)
    for i, p in enumerate(a):
        current = [float("inf")] * len(b)
        for j, q in enumerate(b):
            distance = math.dist(p, q)
            if i == 0 and j == 0:
                current[j] = distance
            else:
                current[j] = max(distance, min(previous[j], current[j-1] if j else float("inf"),
                                               previous[j-1] if j else float("inf")))
        previous = current
    return previous[-1]


def trajectory_distances(prediction, reference, samples=128):
    return {
        "start": math.dist(prediction[0], reference[0]),
        "contact": math.dist(prediction[1], reference[1]),
        "end": math.dist(prediction[-1], reference[-1]),
        "route": discrete_frechet(resample(prediction, samples), resample(reference, samples)),
    }
