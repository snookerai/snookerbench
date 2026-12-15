"""Rest-to-rest shot candidates and compact geometric events (not contact GT)."""
import copy
import math
import numpy as np


def boundary(point, polygon):
    if polygon is None:
        return None, float('inf')
    poly = np.asarray(polygon, dtype=float)
    p = np.array([point['x'], point['y']])
    a, b = poly, np.roll(poly, -1, axis=0)
    v = b-a
    u = np.clip(((p-a)*v).sum(1)/np.maximum((v*v).sum(1), 1e-9), 0, 1)
    distances = np.linalg.norm(p-a-u[:, None]*v, axis=1)
    k = int(np.argmin(distances))
    return k, float(distances[k])


def compact_points(points, width, height, polygon=None):
    """Discard almost straight samples; merge a single localized rail event.

    A polygon should be the table quadrilateral, not a many-vertex cloth hull.
    Source frame provenance is retained. We select actual observed coordinates,
    never snap the path to an imagined cushion intersection.
    """
    if len(points) < 3:
        return copy.deepcopy(points), []
    diag = math.hypot(width, height)
    start, end = points[0], points[-1]
    kept, discarded = [], []
    for point in points[1:-1]:
        near_start = (point['time_sec']-start['time_sec'] <= .60 and
                      math.dist((point['x'], point['y']), (start['x'], start['y'])) < diag*.012)
        near_end = (end['time_sec']-point['time_sec'] <= .30 and
                    math.dist((point['x'], point['y']), (end['x'], end['y'])) < diag*.006)
        angle = point.get('turn_angle_deg')
        if near_start or near_end or point.get('kind') == 'path_sample' or (angle is not None and angle < 17):
            discarded.append(point['frame_index'])
            continue
        edge, distance = boundary(point, polygon)
        candidate = copy.deepcopy(point)
        candidate['nearest_table_edge'] = edge
        candidate['table_boundary_distance_px'] = distance if math.isfinite(distance) else None
        if (kept and edge is not None and edge == kept[-1]['nearest_table_edge']
            and distance <= diag*.055 and kept[-1]['table_boundary_distance_px'] <= diag*.055
            and point['time_sec']-kept[-1]['event_first_time'] <= .4
            and math.dist((point['x'], point['y']), (kept[-1]['x'], kept[-1]['y'])) <= diag*.09):
            old = kept.pop()
            merged = old['merged_source_frames'] + [point['frame_index']]
            selected = candidate if distance < old['table_boundary_distance_px'] else old
            selected.update(merged_source_frames=merged, event_first_time=old['event_first_time'])
            kept.append(selected)
        else:
            candidate.update(merged_source_frames=[point['frame_index']], event_first_time=point['time_sec'])
            kept.append(candidate)
    result = [copy.deepcopy(start)] + kept + [copy.deepcopy(end)]
    # A straight shot has two meaningful endpoints; do not invent a third event.
    for i, p in enumerate(result, 1):
        p['name'] = f'p{i}'
        p['contact_verified'] = False
        p.pop('event_first_time', None)
        if p.get('nearest_table_edge') is not None and p['table_boundary_distance_px'] <= diag*.055:
            p['kind'] = 'cushion_contact_candidate'
            p['kind_zh'] = '吃库或近库转向候选（未确认）'
    return result, discarded


def visible_rest(rows, frame, before, diagonal):
    """Require a contiguous visible stationary window near the motion boundary."""
    target = next((r for r in rows if r['frame_index'] == frame), None)
    if target is None:
        return None
    t = target['relative_time_sec']
    selected = [r for r in rows if (t-.80 <= r['relative_time_sec'] <= t if before
                                   else t <= r['relative_time_sec'] <= t+.80)]
    group = []
    valid = []
    for r in selected:
        if (not r['model_visible'] or r.get('track_x') is None or
            (group and (r['frame_index'] != group[-1]['frame_index']+1 or r['segment_id'] != group[-1]['segment_id']))):
            group = []
        if r['model_visible'] and r.get('track_x') is not None:
            group.append(r)
            while group and r['relative_time_sec']-group[0]['relative_time_sec'] > .40:
                group.pop(0)
            if len(group)>1 and group[-1]['relative_time_sec']-group[0]['relative_time_sec'] >= .32:
                xy = np.array([[x['track_x'],x['track_y']] for x in group])
                if np.linalg.norm(np.ptp(xy,axis=0)) <= max(3.,diagonal*.0025):
                    # Evidence cannot be separated from motion by a long unknown gap.
                    gap = t-group[-1]['relative_time_sec'] if before else group[0]['relative_time_sec']-t
                    if gap <= .20+1e-6:
                        valid.append(dict(first_frame=group[0]['frame_index'],last_frame=group[-1]['frame_index'],
                            duration_sec=group[-1]['relative_time_sec']-group[0]['relative_time_sec'],
                            span_px=float(np.linalg.norm(np.ptp(xy,axis=0)))))
    return (valid[-1] if before else valid[0]) if valid else None


def classify_shot(shot, rows, width, height):
    diagonal = math.hypot(width,height)
    before = visible_rest(rows,shot['start_frame'],True,diagonal)
    after = visible_rest(rows,shot['end_frame'],False,diagonal)
    reasons = []
    if not before: reasons.append('no_visible_stationary_start')
    if not after: reasons.append('no_visible_stationary_end')
    moving = [r for r in rows if shot['start_frame'] <= r['frame_index'] <= shot['end_frame']]
    visible = [r for r in moving if r['model_visible'] and r.get('track_x') is not None]
    if len(visible) < 3:
        reasons.append('insufficient_visible_motion')
    elif np.linalg.norm(np.ptp([[r['track_x'],r['track_y']] for r in visible],axis=0)) < max(24.,diagonal*.012):
        reasons.append('no_substantial_visible_motion')
    if len(visible)/max(1,len(moving)) < .85:
        reasons.append('motion_mostly_uncertain_or_occluded')
    return dict(classification='complete_shot_candidate' if not reasons else 'review_only_motion',
                reasons=reasons, stationary_start_evidence=before, stationary_end_evidence=after,
                human_confirmed=False)
