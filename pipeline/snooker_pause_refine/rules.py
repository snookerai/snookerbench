"""Source-time pause proposals and conservative DINO/core decisions."""
from collections import Counter


def merge(rows):
    out=[]
    for r in sorted(rows,key=lambda r:r['start_seconds']):
        if out and r['start_seconds']<=out[-1]['end_seconds']:
            out[-1]['end_seconds']=max(out[-1]['end_seconds'],r['end_seconds'])
        else:out.append(dict(r))
    return out


def proposal_windows(rows,duration,min_seconds=90,padding=45):
    # Proposals may bridge short OCR noise. They never themselves authorize removal.
    groups=[];group=[]
    for r in rows:
        flag=(r.get('table_visible') is False or r.get('left') is None or r.get('right') is None
              or r.get('points_left')==0 and r.get('points_right')==0 and (r.get('rack_score') or 0)>=.7)
        if not flag:continue
        if group and r['seconds']-group[-1]['seconds']>20:groups.append(group);group=[]
        group.append(r)
    if group:groups.append(group)
    proposals=[dict(start_seconds=max(0,g[0]['seconds']-padding),end_seconds=min(duration,g[-1]['seconds']+padding),signals=['metadata'])
               for g in groups if len(g)>=3 and g[-1]['seconds']-g[0]['seconds']>=min_seconds]
    # No test against an old clip endpoint: pauses can straddle those very errors.
    return merge(proposals)


def continuous_cores(records,min_seconds=90,max_gap=20):
    groups=[];group=[]
    for r in sorted(records,key=lambda r:r['seconds']):
        if not r['wide']:
            if group:groups.append(group);group=[]
            continue
        if group and r['seconds']-group[-1]['seconds']>max_gap:groups.append(group);group=[]
        group.append(r)
    if group:groups.append(group)
    return [g for g in groups if len(g)>=3 and g[-1]['seconds']-g[0]['seconds']>=min_seconds]


def score_context(rows,a,b,frames,window=600):
    known={tuple(f['frame_score']) for f in frames if f.get('frame_score')}
    def stable(subset,before):
        groups=[];group=[]
        for r in subset:
            if type(r.get('left')) is not int or type(r.get('right')) is not int:continue
            pair=(r['left'],r['right'])
            if pair not in known:continue
            if group and (pair!=group[-1][1] or r['seconds']-group[-1][0]>90):groups.append(group);group=[]
            group.append((r['seconds'],pair))
        if group:groups.append(group)
        valid=[g for g in groups if len(g)>=3]
        if not valid:return None
        chosen=valid[-1] if before else valid[0]
        return dict(score=list(chosen[0][1]),observations=len(chosen),first=chosen[0][0],last=chosen[-1][0])
    before=stable([r for r in rows if a-window<=r['seconds']<a],True)
    after=stable([r for r in rows if b<r['seconds']<=b+window],False)
    valid=bool(before and after and tuple(y-x for x,y in zip(before['score'],after['score'])) in ((1,0),(0,1)))
    mode='direct'
    if not valid and before and after and before['score']==after['score']:
        # Broadcasters often advance the won-frame counter and reset points
        # before cutting to the interval camera. Require that zero-point reset,
        # then independently find the preceding, one-frame-lower stable score.
        near=[r for r in rows if a-45<=r['seconds']<a and (r.get('left'),r.get('right'))==tuple(after['score'])]
        zero=[r for r in near if r.get('points_left')==0 and r.get('points_right')==0]
        if len(zero)>=3 and len(zero)>=.7*len(near):
            candidates=[]
            for pair in known:
                if tuple(y-x for x,y in zip(pair,after['score'])) not in ((1,0),(0,1)):continue
                observations=[r for r in rows if a-300<=r['seconds']<zero[0]['seconds'] and (r.get('left'),r.get('right'))==pair]
                if len(observations)>=3:candidates.append(dict(score=list(pair),observations=len(observations),first=observations[0]['seconds'],last=observations[-1]['seconds']))
            if candidates:
                before=max(candidates,key=lambda x:(x['last'],x['observations']));valid=True;mode='score_updated_before_pause'
    return dict(valid=valid,before=before,after=after,mode=mode)


def decisions(records,rows,frames,human_negative):
    out=[]
    for group in continuous_cores(records):
        a,b=group[0]['seconds'],group[-1]['seconds'];reasons=[]
        scores=score_context(rows,a,b,frames)
        if not scores['valid']:reasons.append('frame_score_change_not_confirmed')
        if b-a>2400:reasons.append('unusually_long_pause_needs_review')
        if any(max(a,n['start_seconds'])<min(b,n['end_seconds']) for n in human_negative):reasons.append('human_negative_conflict')
        returns=[r for r in records if b<r['seconds']<=b+60 and not r['wide']]
        if len(returns)<2:reasons.append('return_not_confirmed')
        out.append(dict(start_seconds=a+5,end_seconds=b-5,observed_start=a,observed_end=b,observations=len(group),
                        auto_eligible=not reasons,review_reasons=reasons,score_context=scores,origin='dino_wide',
                        samples=[group[round((len(group)-1)*f)] for f in (.1,.5,.9)]))
    return out
