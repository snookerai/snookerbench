"""Bracket cue departure using a causal stationary anchor, including missed frames."""
import math


def departure_interval(rows, pre_time, prior, max_displacement=3.5):
    observations=[]
    for row in rows:
        if not pre_time <= row['time_s'] <= prior+1:
            continue
        if row.get('view_eligible') is False:break
        balls=[b for b in row['balls'] if b['colour']=='cue_ball' and b['confidence']>=.25]
        if len(balls)==1:
            observations.append(dict(time_s=row['time_s'],pixel=balls[0]['pixel'],
                                     confidence=balls[0]['confidence']))
    anchor=[p for p in observations if p['time_s']<=pre_time+.12]
    if len(anchor)<3:
        return None
    xy=[sorted(p['pixel'][i] for p in anchor)[len(anchor)//2] for i in (0,1)]
    if any(math.dist(p['pixel'],xy)>max_displacement for p in anchor):
        return None
    last_static=anchor[-1]
    for i,p in enumerate(observations):
        if p['time_s']<=last_static['time_s']:
            continue
        if math.dist(p['pixel'],xy)<=max_displacement:
            last_static=p
            continue
        after=observations[i:i+3]
        if len(after)<3 or after[-1]['time_s']-p['time_s']>.5:
            continue
        if not all(math.dist(q['pixel'],xy)>max_displacement for q in after):
            continue
        lo,hi=last_static['time_s'],p['time_s']
        return dict(lower_s=lo,upper_s=hi,estimate_s=(lo+hi)/2,
                    uncertainty_s=(hi-lo)/2,last_static=last_static,first_moving=p,
                    method='causal_pre_anchor_departure_with_missing_frames',
                    precision='frame_PTS_bracket; source_field_phase_estimated')
    return None
