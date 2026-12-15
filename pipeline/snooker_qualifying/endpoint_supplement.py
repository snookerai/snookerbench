"""Shared, evidence-only recovery of missing endpoints from existing detections.

Known nodes and source observations are immutable. A reappearing stationary cue
locates an endpoint, not the unobserved path. Next-shot identity is corroboration,
never permission to use next-shot motion or another camera's coordinates.
"""
import copy
import numpy as np
from event_routes import distance, observation

VERSION = 'endpoint-supplement-v2'
KINDS = ('stationary_start', 'first_contact', 'rest')


def missing_endpoints(result):
    return [p['name'] for p in result.get('cue_points', [])
            if p.get('kind') in KINDS and p.get('pixel') is None]


def static_anchor(rows, lo, hi, expected, min_duration=.48):
    """Return actual stationary witnesses; resets on ambiguity, cuts and gaps."""
    stable=[];found=None
    for row in rows:
        if not lo <= row['time_s'] < hi:continue
        balls=[b for b in row['balls'] if b.get('colour')=='cue_ball'
               and b.get('confidence',0)>=.6 and not b.get('proposal_method')]
        if row.get('view_eligible') is False or len(balls)!=1:
            stable=[];continue
        p=observation(row,balls[0])
        if distance(p['pixel'],expected)>6:
            stable=[];continue
        if stable and (p['time_s']-stable[-1]['time_s']>.081
                       or distance(p['pixel'],stable[0]['pixel'])>2.5):stable=[]
        stable.append(p)
        stable=[q for q in stable if p['time_s']-q['time_s']<=.8]
        if len(stable)<10 or stable[-1]['time_s']-stable[0]['time_s']<min_duration-1e-6:continue
        xy=np.array([q['pixel'] for q in stable]);med=np.median(xy,axis=0)
        if np.max(np.linalg.norm(xy-med,axis=1))>2.5:continue
        if distance(np.median(xy[:3],axis=0),np.median(xy[-3:],axis=0))>1.5:continue
        witness=min(stable,key=lambda q:distance(q['pixel'],med))
        found=(copy.deepcopy(witness),copy.deepcopy(stable))
    return found


def cue_seed(shot):
    seeds=[b for b in shot.get('ball_inventory',[]) if b.get('colour')=='cue_ball'
           and b.get('confidence',0)>=.5 and not b.get('proposal_method')]
    return seeds[0] if len(seeds)==1 else None


def located_node(old,witness,support,status):
    node=dict(witness,name=old['name'],kind=old['kind'],status=status,observed=True,
              training_mask=False,support_times_s=[p['time_s'] for p in support],
              recovery_version=VERSION)
    x,y=node['pixel'];node.update(x=x,y=y,x_normalized=x/1920,y_normalized=y/1080)
    return node


def supplement_cached_endpoints(route,shot,shots,rows):
    """Only fill null P1/rest; no source decoding, no invented end-of-frame."""
    r=copy.deepcopy(route);nodes=r.get('points',[])
    if not nodes or not any(p.get('pixel') is None and p['kind'] in ('stationary_start','rest') for p in nodes):return r
    strike=shot.get('strike_time_s')
    if strike is None:return r
    audit=r.setdefault('endpoint_supplement',{});audit['version']=VERSION
    seed=cue_seed(shot)
    if nodes[0]['pixel'] is None and seed:
        # The first tracked centre can already be far along the shot. Use the
        # actual pre-stroke inventory as the spatial prior, then demand frames.
        lo=strike-1.6
        blocked=any(row.get('view_eligible') is False and lo<=row['time_s']<=strike for row in rows)
        evidence=None if blocked else static_anchor(rows,lo,strike-.04,seed['pixel'])
        audit['p1']=dict(status='camera_interruption' if blocked else 'insufficient_static_support',window=[lo,strike-.04])
        if evidence:
            witness,support=evidence
            later=[p['time_s'] for p in nodes[1:] if p.get('time_s') is not None]
            if not later or witness['time_s']<min(later):
                nodes[0]=located_node(nodes[0],witness,support,'inventory_correlated_static_support')
                r['start_supplementary_observations']=support
                r['blockers']=[b for b in r['blockers'] if b!='stationary_start_unresolved']
                audit['p1']['status']='recovered'
    if nodes[-1]['kind']=='rest' and nodes[-1]['pixel'] is None:
        index=next(i for i,s in enumerate(shots) if s['id']==shot['id'])
        nxt=shots[index+1] if index+1<len(shots) else None
        track=r.get('accepted_observations',[])
        next_seed=cue_seed(nxt) if nxt else None
        audit['rest']=dict(status='no_bounded_same_view_next_stroke_anchor')
        # No list-end fallback: only confirmed_final_stroke may authorize that.
        if track and nxt and next_seed and nxt.get('strike_time_s') is not None and nxt.get('pre_image_time_s',nxt.get('input_time_s')) is not None:
            next_input=nxt.get('pre_image_time_s',nxt.get('input_time_s'))
            end=min(nxt['strike_time_s']-.4,next_input+.04,track[-1]['time_s']+30)
            start=max(track[-1]['time_s'],max((p['time_s'] for p in nodes[:-1] if p.get('time_s') is not None),default=strike)+.4)
            # A camera change anywhere between the old route and the next
            # inventory invalidates that inventory as a same-view anchor.
            cut=any(row.get('view_eligible') is False and track[-1]['time_s']<=row['time_s']<=next_input for row in rows)
            cut=cut or any('camera_interruption' in g.get('reasons',[]) and g['window'][1]>=track[-1]['time_s'] and g['window'][0]<=next_input for g in r.get('gaps',[]))
            evidence=None if cut else static_anchor(rows,start+.001,end,next_seed['pixel'],min_duration=.64)
            audit['rest']=dict(status='camera_interruption' if cut else 'insufficient_static_support',window=[start,end],next_shot_id=nxt['id'])
            if evidence:
                witness,support=evidence
                nodes[-1]=located_node(nodes[-1],witness,support,'same_view_static_reacquisition')
                nodes[-1]['time_semantics']='static_witness_not_exact_stop_instant'
                r['terminal_reacquisition_observations']=support
                r['accepted_observations']=track+support
                if support[0]['time_s']-track[-1]['time_s']>.081:
                    r['gaps'].append(dict(window=[track[-1]['time_s'],support[0]['time_s']],reasons=['missing_or_rejected_measurements']))
                r['blockers']=[b for b in r['blockers'] if b!='rest_unresolved']
                if r['gaps'] and 'unresolved_observation_intervals' not in r['blockers']:r['blockers'].append('unresolved_observation_intervals')
                r.pop('terminal_last_observation',None)
                r['terminal_audit']=dict(status='restored',method='same_view_static_reacquisition',support_times_s=nodes[-1]['support_times_s'])
                audit['rest']['status']='recovered'
    r['complete_candidate']=not r.get('blockers')
    return r
