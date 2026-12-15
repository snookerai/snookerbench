"""Associate audited score updates with source-observed cue departures."""
import argparse
import json
from pathlib import Path
import numpy as np
from scan_scores import save


def cue_rows(rows):
    ps=[]
    for row in rows:
        cues=[b for b in row['balls'] if b['colour']=='cue_ball' and b['confidence']>=.5]
        if len(cues)!=1:continue
        ps.append(dict(time=row['time_s'],pixel=cues[0]['pixel'],radius=cues[0]['radius_px'],row=row))
    return ps


def onsets_and_rests(ps):
    onsets=[];rests=[];armed=None;last=-1e9
    for i,p in enumerate(ps):
        before=[q for q in ps[max(0,i-50):i+1] if p['time']-.85<=q['time']]
        if len(before)<4 or before[-1]['time']-before[0]['time']<.55:continue
        if max(b['time']-a['time'] for a,b in zip(before,before[1:]))>.41:continue
        xy=np.array([q['pixel'] for q in before]);med=np.median(xy,axis=0)
        tol=max(2.,p['radius']*.22)
        if np.quantile(np.linalg.norm(xy-med,axis=1),.9)<tol and np.linalg.norm(np.array(p['pixel'])-med)<tol:
            armed=dict(time_s=p['time'],pixel=med.tolist(),static_start_s=before[0]['time'],row=p['row'])
            rests.append(armed);continue
        if armed is None or p['time']-armed['time_s']>1.3:continue
        follow=ps[i:i+3]
        if len(follow)!=3 or follow[-1]['time']-p['time']>.65:continue
        if any(np.linalg.norm(np.array(q['pixel'])-armed['pixel'])<max(4.,p['radius']*.4) for q in follow):continue
        if armed['time_s']-last>3.:
            onsets.append(dict(armed,first_motion_s=p['time'],support_times=[q['time'] for q in follow]))
            last=armed['time_s']
        armed=None
    return onsets,rests


def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);args=p.parse_args();r=args.base
    cfg=json.loads((r/'config.json').read_text())
    rows=[json.loads(x) for x in (r/'scout/detections.jsonl').read_text().splitlines()]
    onsets,rests=onsets_and_rests(cue_rows(rows));events=cfg['score_events'];shots=[]
    for i,e in enumerate(events):
        lower=events[i-1]['score_time_s'] if i else cfg['windows'][0][0]
        options=[o for o in onsets if max(lower,e['score_time_s']-45)<o['time_s']<e['score_time_s']]
        chosen=max(options,key=lambda o:o['time_s'],default=None)
        s=dict(e,visit_id=cfg['visit_id'],id=f'shot-{i+1:03d}',onset_candidates=options,
               timing_status='observed_scout' if chosen else 'unresolved',onset=chosen)
        shots.append(s)
    windows=[]
    for i,s in enumerate(shots):
        if s['onset'] is None:
            lo=max(cfg['windows'][0][0],s['previous_score_time_s']-1.)
            end=min(cfg['windows'][0][1],s['score_time_s']+6.)
            s['fine_window']=[lo,end]
            if windows and lo<=windows[-1][1]:windows[-1][1]=max(windows[-1][1],end)
            else:windows.append([lo,end])
            continue
        strike=s['onset']['time_s']
        nxt=next((x['onset']['time_s'] for x in shots[i+1:] if x['onset']),cfg['windows'][0][1])
        terminal=next((x for x in rests if strike+1.2<x['static_start_s'] and x['time_s']<min(nxt,s['score_time_s']+12)),None)
        end=min(nxt-.2,terminal['time_s']+.4 if terminal else s['score_time_s']+6,cfg['windows'][0][1])
        s.update(strike_prior_s=strike,end_prior_s=end,terminal_scout=terminal)
        lo=max(cfg['windows'][0][0],s['onset']['static_start_s']-1.)
        s['fine_window']=[lo,end]
        if windows and lo<=windows[-1][1]:windows[-1][1]=max(windows[-1][1],end)
        else:windows.append([lo,end])
    fine=dict(cfg,windows=windows)
    save(r/'shots_scout.json',shots);save(r/'fine_config.json',fine)
    save(r/'motion_audit.json',dict(onsets=onsets,rest_count=len(rests),scoring_updates=len(events),
        matched=sum(s['onset'] is not None for s in shots),unresolved=[s['id'] for s in shots if not s['onset']],
        fine_duration_s=sum(b-a for a,b in windows),all_candidates_preserved=True))
    print(json.dumps(dict(onsets=len(onsets),matched=sum(s['onset'] is not None for s in shots),
        unresolved=[s['id'] for s in shots if not s['onset']],fine_duration_s=sum(b-a for a,b in windows))),flush=True)


if __name__=='__main__':main()
