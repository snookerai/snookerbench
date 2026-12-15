"""Temporal score consensus and source-time frame plans. Never guesses missing footage."""
from collections import Counter
import math


def stable_blocks(reads,min_observations=3,max_gap=35):
    blocks=[]
    for row in sorted(reads,key=lambda r:r['seconds']):
        left,right=row.get('left'),row.get('right')
        if left is None or right is None:continue
        if not all(type(x) is int and 0<=x<=50 for x in (left,right)):continue
        pair=(left,right)
        if (not blocks or blocks[-1]['pair']!=pair or
                row['seconds']-blocks[-1]['rows'][-1]['seconds']>max_gap):
            blocks.append(dict(pair=pair,rows=[]))
        blocks[-1]['rows'].append(row)
    return [b for b in blocks if len(b['rows'])>=min_observations]


def stable_states(reads,min_observations=3,max_gap=35):
    blocks=stable_blocks(reads,min_observations,max_gap)
    if not blocks:return []
    # Select the most supported monotonic chain, rather than trusting an intro,
    # an old replay, or an isolated future OCR error as the initial state.
    costs=[];parents=[]
    for i,b in enumerate(blocks):
        weight=len(b['rows']);best=weight;parent=None
        for j,a in enumerate(blocks[:i]):
            dl=b['pair'][0]-a['pair'][0];dr=b['pair'][1]-a['pair'][1]
            if dl<0 or dr<0:continue
            candidate=costs[j]+weight-max(0,dl+dr-1)*2
            if candidate>best:best,parent=candidate,j
        costs.append(best);parents.append(parent)
    index=max(range(len(blocks)),key=lambda i:costs[i]);selected=[]
    while index is not None:selected.append(blocks[index]);index=parents[index]
    states=[]
    for block in reversed(selected):
        pair=block['pair'];rows=block['rows'];best=[r['best_of'] for r in rows if r.get('best_of')]
        best_of=Counter(best).most_common(1)[0][0] if best else None
        if states and (states[-1]['left'],states[-1]['right'])==pair:
            states[-1]['last_seconds']=rows[-1]['seconds'];states[-1]['observations']+=len(rows)
            continue
        terminal=best_of is not None and max(pair)>=(best_of//2+1)
        states.append(dict(left=pair[0],right=pair[1],best_of=best_of,terminal=terminal,
            first_seconds=rows[0]['seconds'],last_seconds=rows[-1]['seconds'],observations=len(rows)))
    return states


def score_history(states,reads=None):
    """Audit won-frame scores; never impose +1 on points within a frame."""
    records=[];issues=[]
    for i,state in enumerate(states):
        pair=[state['left'],state['right']]
        expected=[] if state.get('terminal') else [[pair[0]+1,pair[1]],[pair[0],pair[1]+1]]
        records.append(dict(score=pair,first_seconds=state['first_seconds'],last_seconds=state['last_seconds'],
            observations=state['observations'],terminal=state.get('terminal',False),expected_next=expected))
        if not i:continue
        previous=records[i-1]
        if pair==previous['score']:continue
        if pair not in previous['expected_next']:
            issues.append(dict(from_score=previous['score'],to_score=pair,expected_next=previous['expected_next'],
                start_seconds=previous['last_seconds'],end_seconds=state['first_seconds'],
                search_start_seconds=previous['first_seconds'],
                reason='change_after_terminal_score' if previous['terminal'] else 'not_a_single_frame_increment'))
    if records and reads is not None:
        first=records[0]
        prefix=[b for b in stable_blocks(reads) if b['rows'][-1]['seconds']<first['first_seconds']
                and list(b['pair'])!=first['score'] and all(a<=c for a,c in zip(b['pair'],first['score']))]
        if prefix:
            b=prefix[0];left,right=b['pair']
            issues.insert(0,dict(from_score=[left,right],to_score=first['score'],expected_next=[[left+1,right],[left,right+1]],
                start_seconds=b['rows'][-1]['seconds'],end_seconds=first['first_seconds'],
                search_start_seconds=b['rows'][0]['seconds'],reason='stable_predecessor_was_dropped'))
    return dict(valid=bool(records) and not issues,initial_score=records[0]['score'] if records else None,
        rule='Only (left+1,right) or (left,right+1); this applies to won frames, not frame points.',
        records=records,issues=issues)


def plan_frames(reads,states,duration,preroll=5):
    if not states:raise ValueError('no reliable score states; inspect profile/OCR evidence')
    if not math.isfinite(duration) or duration<=0:raise ValueError('invalid duration')
    live=[s for s in states if not s['terminal']]
    if not live:raise ValueError('only terminal score observed; no game footage confirmed')
    frames=[]
    for i,state in enumerate(live):
        nearby=[r for r in reads if r.get('left')==state['left'] and r.get('right')==state['right']
            and state['first_seconds']-10<=r['seconds']<=min(state['last_seconds'],state['first_seconds']+180)]
        zero=[r for r in nearby if r.get('points_left')==0 and r.get('points_right')==0]
        racks=[r for r in zero if (r.get('rack_score') or 0)>=.7]
        reasons=[]
        if len(racks)>=2 and len(zero)>=2:
            anchor=min(r['seconds'] for r in zero)
            reason='rack_and_zero_points' if min(r['seconds'] for r in racks)<=anchor+.1 else 'score_reset_before_rack'
        elif len(zero)>=2:anchor=min(r['seconds'] for r in zero);reason='zero_points';reasons.append('rack_not_confirmed')
        else:anchor=state['first_seconds'];reason='score_change';reasons.append('opening_layout_unconfirmed')
        evidence=min(zero or nearby,key=lambda r:r['seconds']) if nearby else None
        rack_end=anchor
        if racks:
            for row in sorted(racks,key=lambda r:r['seconds']):
                if row['seconds']-rack_end>7:break
                rack_end=row['seconds']
        # Broadcast title cards often cover the score while the player breaks.
        # Recover the rack just before the first new score, rather than start
        # at the first post-break scoreboard. Never use a lone rack image.
        lower=max(0.,state['first_seconds']-90)
        if i:lower=max(lower,live[i-1]['first_seconds']+10,live[i-1]['last_seconds']-15)
        early=[r for r in reads if lower<=r['seconds']<=state['first_seconds'] and (r.get('rack_score') or 0)>=.7
            and (r.get('left') is None or (r.get('left'),r.get('right'))==(state['left'],state['right'])
                 or (r.get('points_left')==0 and r.get('points_right')==0))]
        groups=[]
        for row in sorted(early,key=lambda r:r['seconds']):
            if not groups or row['seconds']-groups[-1][-1]['seconds']>7:groups.append([])
            groups[-1].append(row)
        supported=[g for g in groups if g[-1]['seconds']-g[0]['seconds']>=.8]
        if i:
            previous_pair=(live[i-1]['left'],live[i-1]['right'])
            def conflicts_previous_play(group):
                later=[r for r in reads if group[0]['seconds']<r['seconds']<state['first_seconds']
                    and (r.get('left'),r.get('right'))==previous_pair
                    and r.get('points_left') is not None and r.get('points_right') is not None
                    and max(r['points_left'],r['points_right'])>0]
                return len(later)>=2 and max(r['seconds'] for r in later)-min(r['seconds'] for r in later)>=.8
            supported=[g for g in supported if not conflicts_previous_play(g)]
        if len(zero)>=2 and supported and supported[0][0]['seconds']<anchor:
            evidence=supported[0][0];anchor=evidence['seconds'];reason='rack_before_score_display'
            rack_end=supported[0][-1]['seconds']
            reasons=['opening_score_hidden']
        start=max(0.,anchor-preroll)
        if i==0:start=0. # Keep the source introduction rather than lose a hidden first break.
        if i and start<=frames[-1]['start_seconds']:raise ValueError('non-increasing game starts')
        if i:
            previous=live[i-1];delta=state['left']+state['right']-previous['left']-previous['right']
            if delta!=1:reasons.append('score_jump')
        prior_live=[]
        if i:
            previous_pair=(live[i-1]['left'],live[i-1]['right'])
            prior_live=[r['seconds'] for r in reads if live[i-1]['first_seconds']<=r['seconds']<state['first_seconds']
                and (r.get('left'),r.get('right'))==previous_pair
                and r.get('points_left') is not None and r.get('points_right') is not None
                and max(r['points_left'],r['points_right'])>0]
            if len(prior_live)>=2:start=min(anchor,max(start,max(prior_live)+1.))
            if start<=frames[-1]['start_seconds']:raise ValueError('non-increasing game starts after prior-play guard')
        frames.append(dict(frame_number=state['left']+state['right']+1,frame_score=[state['left'],state['right']],
            start_seconds=start,anchor_seconds=anchor,boundary_reason=reason,
            opening_evidence_end_seconds=rack_end,
            previous_play_last_seconds=max(prior_live) if len(prior_live)>=2 else None,
            needs_review=bool(reasons),review_reasons=reasons,
            partial_start=i==0 and reason=='score_change',evidence_image=evidence.get('image') if evidence else None))
    terminal=next((s for s in states if s['terminal'] and s['first_seconds']>frames[-1]['start_seconds']),None)
    last_end=min(duration,terminal['first_seconds']+3) if terminal else duration
    for i,frame in enumerate(frames):
        frame['end_seconds']=frames[i+1]['start_seconds'] if i+1<len(frames) else last_end
        frame['source_end_unconfirmed']=i==len(frames)-1 and terminal is None
        if frame['end_seconds']<=frame['start_seconds']:raise ValueError('empty frame interval')
    return dict(frames=frames,score_states=states,prefix_seconds=frames[0]['start_seconds'],
                suffix_seconds=max(0.,duration-last_end),terminal_observed=terminal is not None)
