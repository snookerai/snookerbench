"""Conservative replay intervals on the original source-frame timeline."""
import math


def _source(total_frames, fps):
    if type(total_frames) is not int or total_frames <= 0 or not math.isfinite(fps) or fps <= 0:
        raise ValueError('positive frame count and finite frame rate required')


def group_hits(hits, max_gap):
    if type(max_gap) is not int or max_gap < 1:
        raise ValueError('positive grouping distance required')
    ordered = sorted(hits, key=lambda h: h['frame'])
    groups = []
    for hit in ordered:
        if (type(hit['frame']) is not int or hit['frame'] < 0
                or not math.isfinite(hit['mse']) or not 0 <= hit['mse'] <= 1):
            raise ValueError('invalid template hit')
        if not groups or hit['frame']-groups[-1][-1]['frame'] > max_gap:
            groups.append([])
        if groups[-1] and hit['frame'] == groups[-1][-1]['frame']:
            if hit['mse'] < groups[-1][-1]['mse']:
                groups[-1][-1] = dict(hit)
        else:
            groups[-1].append(dict(hit))
    return groups


def make_events(hits, total_frames, fps, pre_seconds=.5, post_seconds=1.):
    _source(total_frames, fps)
    if any(not math.isfinite(v) or v < 0 for v in (pre_seconds, post_seconds)):
        raise ValueError('invalid animation guards')
    groups = group_hits(hits, max(1, round(fps*.2)))
    result = []
    for index, group in enumerate(groups):
        if group[-1]['frame'] >= total_frames:
            raise ValueError('hit outside source')
        best = min(group, key=lambda h: (h['mse'], h['frame']))
        peak = best['frame']
        result.append(dict(event_id=index+1, peak_frame=peak,
            start_frame=max(0, min(group[0]['frame'], peak-math.ceil(pre_seconds*fps))),
            end_frame=min(total_frames, max(group[-1]['frame']+1, peak+math.ceil(post_seconds*fps)+1)),
            matching_frames=[h['frame'] for h in group], minimum_mse=best['mse'],
            boundary_strategy='conservative_template_peak_guard',
            may_include_live_margin=True))
    return result


def partition_timeline(events, total_frames, fps, min_pair_seconds=2., max_pair_seconds=45.):
    """Only locally unique pairs become replay; ambiguity cannot flip later events."""
    _source(total_frames, fps)
    if (not all(math.isfinite(x) for x in (min_pair_seconds, max_pair_seconds))
            or not 0 < min_pair_seconds < max_pair_seconds):
        raise ValueError('invalid replay pairing limits')
    ordered = sorted(events, key=lambda e: e['peak_frame'])
    for e in ordered:
        if (any(type(e[k]) is not int for k in ('start_frame', 'peak_frame', 'end_frame'))
                or not 0 <= e['start_frame'] <= e['peak_frame'] < e['end_frame'] <= total_frames):
            raise ValueError('invalid event bounds')
    if any(a['peak_frame'] >= b['peak_frame'] for a, b in zip(ordered, ordered[1:])):
        raise ValueError('events must have unique peaks')
    components = []
    for e in ordered:
        if components:
            gap = (e['peak_frame']-components[-1][-1]['peak_frame'])/fps
        if not components or not min_pair_seconds <= gap <= max_pair_seconds:
            components.append([])
        components[-1].append(e)
    replay, uncertain = [], []
    for component in components:
        ids = [e['event_id'] for e in component]
        if len(component) == 2:
            replay.append((component[0]['start_frame'], component[-1]['end_frame'], ids))
        else:
            guard = math.ceil(max_pair_seconds*fps)
            uncertain.append((max(0, component[0]['start_frame']-guard),
                              min(total_frames, component[-1]['end_frame']+guard), ids))
    # If orphan uncertainty touches a proposed pair, downgrade the complete pair.
    changed = True
    while changed:
        changed = False
        for pair in list(replay):
            if any(pair[0] < region[1] and region[0] < pair[1] for region in uncertain):
                uncertain.append(pair); replay.remove(pair); changed = True
    boundaries = sorted({0, total_frames, *[n for r in replay+uncertain for n in r[:2]]})
    parts = []
    for start, end in zip(boundaries, boundaries[1:]):
        unknown = [r for r in uncertain if r[0] <= start and end <= r[1]]
        known = [r for r in replay if r[0] <= start and end <= r[1]]
        kind = 'uncertain' if unknown else 'replay' if known else 'normal'
        event_ids = sorted({i for r in (unknown or known) for i in r[2]})
        reason = {'normal': 'outside_replay_and_uncertain_regions',
                  'replay': 'isolated_adjacent_transition_pair',
                  'uncertain': 'ambiguous_or_orphan_transition_neighborhood'}[kind]
        if parts and parts[-1]['kind'] == kind:
            parts[-1]['end_frame'] = end
            parts[-1]['event_ids'] = sorted(set(parts[-1]['event_ids']+event_ids))
        else:
            parts.append(dict(kind=kind, start_frame=start, end_frame=end,
                              event_ids=event_ids, reason=reason))
    return parts


def frame_bounds_to_pts(start, end, pts, terminal):
    if (type(start) is not int or type(end) is not int or not 0 <= start < end <= len(pts)
            or not math.isfinite(terminal) or terminal <= pts[-1]
            or any(not math.isfinite(v) for v in pts)
            or any(a >= b for a, b in zip(pts, pts[1:]))):
        raise ValueError('invalid frame bounds or source timestamps')
    return pts[start], pts[end] if end < len(pts) else terminal


def sequential_pair_plan(events, total_frames, fps, min_replay_seconds=2., max_replay_seconds=45.):
    """Pair 1–2,3–4 globally; duration gates do not slide or repair parity."""
    _source(total_frames,fps)
    if (not all(math.isfinite(x) for x in (min_replay_seconds,max_replay_seconds))
            or not 0<min_replay_seconds<max_replay_seconds):raise ValueError('invalid replay duration limits')
    ordered=sorted(events,key=lambda e:e['peak_frame'])
    ids=[e['event_id'] for e in ordered]
    if len(ids)!=len(set(ids)) or any(type(i) is not int or i<1 for i in ids):
        raise ValueError('event ids must be unique positive integers')
    for e in ordered:
        if (any(type(e[k]) is not int for k in ('start_frame','peak_frame','end_frame'))
                or not 0<=e['start_frame']<=e['peak_frame']<e['end_frame']<=total_frames):
            raise ValueError('invalid event source bounds')
    if any(a['peak_frame']>=b['peak_frame'] for a,b in zip(ordered,ordered[1:])):
        raise ValueError('duplicate transition peaks')
    plan=dict(strategy='sequential',event_count=len(ordered),even_event_count=len(ordered)%2==0,
        assumptions=['source_starts_live','template_events_not_missed_or_spurious'],pairs=[],intervals=[],warnings=[])
    if len(ordered)%2:
        plan.update(ready=False,warnings=['odd_event_count_phase_unknown'],intervals=[dict(
            kind='uncertain',start_frame=0,end_frame=total_frames,event_ids=ids,
            reason='odd_event_count_phase_unknown')])
        return plan
    for index,(a,b) in enumerate(zip(ordered[::2],ordered[1::2]),1):
        duration=(b['end_frame']-a['start_frame'])/fps
        accepted=min_replay_seconds<=duration<=max_replay_seconds
        reason='fixed_sequential_pair' if accepted else 'duration_out_of_bounds'
        if a['end_frame']>b['start_frame']:accepted,reason=False,'overlapping_transition_guards'
        plan['pairs'].append(dict(pair_index=index,event_ids=[a['event_id'],b['event_id']],
            start_frame=a['start_frame'],end_frame=b['end_frame'],duration_seconds=duration,
            accepted=accepted,reason=reason))
    for a,b in zip(plan['pairs'],plan['pairs'][1:]):
        if a['end_frame']>b['start_frame']:
            for pair in (a,b):pair.update(accepted=False,reason='overlapping_guards')
    bounds=sorted({0,total_frames,*[n for p in plan['pairs'] for n in (p['start_frame'],p['end_frame'])]})
    for start,end in zip(bounds,bounds[1:]):
        covering=[p for p in plan['pairs'] if p['start_frame']<=start and end<=p['end_frame']]
        rejected=[p for p in covering if not p['accepted']]
        kind='uncertain' if rejected else 'replay' if covering else 'normal'
        event_ids=sorted({i for p in covering for i in p['event_ids']})
        reason=';'.join(sorted({p['reason'] for p in covering})) if covering else 'outside_sequential_pairs'
        parts=plan['intervals']
        if parts and parts[-1]['kind']==kind and kind!='replay':
            parts[-1]['end_frame']=end
            parts[-1]['event_ids']=sorted(set(parts[-1]['event_ids']+event_ids))
            if reason not in parts[-1]['reason']:parts[-1]['reason']+=';'+reason
        else:parts.append(dict(kind=kind,start_frame=start,end_frame=end,event_ids=event_ids,reason=reason))
    plan['ready']=all(p['accepted'] for p in plan['pairs'])
    if not ordered:plan['warnings'].append('no_template_events_is_not_proof_of_no_replay')
    if not plan['ready']:plan['warnings'].append('rejected_pairs_require_review_without_reindexing')
    return plan
