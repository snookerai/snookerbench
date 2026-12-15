"""Conservative automatic 50+ visit candidates from two-model score states.

Processing eligibility is not human verification or a training truth label.
Uncertain boundaries split candidates instead of joining over missing evidence.
"""
from labels import COLOURS


def extract_visits(states, raw_rows, minimum=50):
    candidates=[]; rejected=[]; current=[]; side=None; previous=None; clearance=False
    def flush(reason):
        nonlocal current,side,clearance
        if current:
            gain=sum(e['points'] for e in current)
            if gain>=minimum:
                candidates.append(dict(side=side,points=gain,events=current,end_reason=reason))
            else:rejected.append(dict(reason=reason,points=gain,start=current[0]['previous_score_time_s'],end=current[-1]['score_time_s']))
        current=[];side=None;clearance=False
    def valid(s):
        evidence=s.get('digitEvidence',[])
        strong_first=len(evidence)==2 and all(e.get('confidence',0)>=.85 for e in evidence)
        # A transition frame may still contain a scoreboard animation. Accept
        # sustained agreement, not a single low-confidence transition sample.
        corroborated=(len(evidence)==2 and min(e.get('confidence',0) for e in evidence)>=.75
            and s.get('repetitions',0)>=3 and len(s.get('crosscheck',{}).get('evidence',[]))==2
            and all(e.get('confidence',0)>=.95 for e in s['crosscheck']['evidence'])
            and sum(r.get('scores')==s['scores'] and r.get('activeSide')==s['activeSide']
                    and len(r.get('digitEvidence',[]))==2
                    and all(e.get('confidence',0)>=.85 for e in r['digitEvidence'])
                    for r in raw_rows if s['originalTimeS']<=r['originalTimeS']<=s.get('stableThroughS',s['originalTimeS']))>=3)
        return (s.get('activeSide') in (0,1) and s.get('crosscheck',{}).get('agrees') is True
            and all(isinstance(x,int) and not isinstance(x,bool) and 0<=x<=200 for x in s['scores'])
            and (strong_first or corroborated))
    for state in states:
        if not valid(state):
            flush('uncertain_score_or_arrow');previous=None;continue
        if previous is None:
            previous=state;continue
        t=state['originalTimeS'];p=previous
        delta=[b-a for a,b in zip(p['scores'],state['scores'])]
        active=state['activeSide']
        # Look at RAW arrows as well, so a brief opponent turn cannot disappear
        # when the stable-state filter removes its scores.
        boundary=p.get('stableThroughS',p['originalTimeS'])
        wrong_arrow=any(r.get('activeSide')==1-active for r in raw_rows
                        if boundary<r['originalTimeS']<=t)
        gap=t-boundary>8
        if active!=p['activeSide'] or wrong_arrow or gap or state['frameId']!=p['frameId']:
            flush('turn_change_or_observation_gap');previous=state;continue
        if delta==[0,0]:
            previous=state;continue
        points=delta[active]
        if delta[1-active]!=0 or not 1<=points<=7:
            flush('score_reset_foul_or_missing_update');previous=state;continue
        if current and side!=active:flush('player_change')
        # Alternating red/colour; final colour may enter yellow..black clearance.
        if current:
            last=current[-1]['points']
            seq=[e['points'] for e in current]
            if clearance:
                allowed=last<7 and points==last+1
            else:
                allowed=(last==1 and 2<=points<=7) or (last>=2 and points==1)
                entering_clearance=len(seq)>=2 and seq[-2]==1 and last>=2 and points==2
                # If the colour after the last red was yellow, the next yellow
                # must still be observed: red, yellow, yellow, green, ...
                if entering_clearance:
                    clearance=True;allowed=True
            if not allowed:
                flush('score_sequence_ambiguous')
        side=active
        current.append(dict(id=len(current)+1,score_time_s=t,previous_score_time_s=p['originalTimeS'],
            points=points,score_after=state['scores'][active],scoring_colour=COLOURS[points],
            score_evidence=state['scoreImage'],score_evidence_status='automatic_two_model_temporal_candidate'))
        previous=state
    flush('clip_or_observed_sequence_end')
    return candidates,rejected
