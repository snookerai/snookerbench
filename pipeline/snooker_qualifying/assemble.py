"""Export real pre-shot frames and measured (not fitted) ball trajectories."""
import argparse
import csv
import json
import time
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scan_scores import save
from video import frame_at
from labels import link_next_colours, validate_shots
from discover import cue_rows, onsets_and_rests


def distance(a,b):return float(np.linalg.norm(np.asarray(a)-np.asarray(b)))


def cue_track(rows):
    result=[];last=None;previous=None
    for r in rows:
        cs=[b for b in r['balls'] if b['colour']=='cue_ball' and b['confidence']>=.35]
        if not cs:continue
        if last is None:
            if len(cs)!=1:continue
            chosen=cs[0]
        else:
            dt=r['time_s']-last['time_s'];vel=np.zeros(2)
            if previous is not None and last['time_s']-previous['time_s']<=.12:
                vel=(np.asarray(last['pixel'])-previous['pixel'])/(last['time_s']-previous['time_s'])
            pred=np.asarray(last['pixel'])+np.clip(vel*dt,-150,150)
            opts=sorted((distance(c['pixel'],pred),i) for i,c in enumerate(cs))
            if len(opts)>1 and opts[1][0]-opts[0][0]<12:continue
            chosen=cs[opts[0][1]]
            if dt<=.16 and distance(chosen['pixel'],last['pixel'])>max(100,dt*2500):continue
        p=dict(time_s=r['time_s'],frame_index=r['frame_index'],pts=r['pts'],time_base=r['time_base'],
               **({'source_time_origin_s':r['source_time_origin_s']} if 'source_time_origin_s' in r else {}),source_field=r.get('source_field'),
               pixel=chosen['pixel'],confidence=chosen['confidence'],radius_px=chosen['radius_px'],
               observed=True,interpolated=False,segment_break=last is None or r['time_s']-last['time_s']>.12)
        result.append(p);previous=last;last=p
    return result


def refine_onset(track,prior):
    before=[p for p in track if prior-.8<=p['time_s']<=prior+.12]
    if len(before)<6:return prior,None
    med=np.median([p['pixel'] for p in before[:min(10,len(before))]],axis=0)
    for i,p in enumerate(track):
        if not prior-.24<=p['time_s']<=prior+.8:continue
        after=track[i:i+3]
        if len(after)<3 or after[-1]['time_s']-p['time_s']>.13:continue
        if all(distance(q['pixel'],med)>3.5 for q in after):
            prev=track[i-1] if i else p
            return (prev['time_s']+p['time_s'])/2,dict(last_static=prev,first_moving=p,
                uncertainty_s=(p['time_s']-prev['time_s'])/2,method='native_static_to_moving')
    return prior,None


def object_tracks(rows,pre):
    seeds=sorted([b for b in pre['balls'] if b['colour']!='cue_ball' and b['confidence']>=.5
                  and not b.get('proposal_method')],
                 key=lambda b:(b['colour'],b['pixel'][0],b['pixel'][1]))
    tracks=[];counts={}
    for b in seeds:
        c=b['colour'];counts[c]=counts.get(c,0)+1
        tracks.append(dict(id=f'{c}-{counts[c]:02d}',colour=c,initial_pixel=b['pixel'],
            radius_px=b['radius_px'],points=[],ambiguities=0))
    for row in rows:
        if row['time_s']<pre['time_s']:continue
        if row.get('view_eligible') is False:break
        for colour in set(t['colour'] for t in tracks):
            tt=[t for t in tracks if t['colour']==colour]
            bb=[b for b in row['balls'] if b['colour']==colour and b['confidence']>=.25
                and not (b.get('proposal_method') and any(
                    c['colour']!=colour and c['confidence']>.55 and not c.get('proposal_method')
                    and distance(b['pixel'],c['pixel'])<max(22.,2*c['radius_px'])
                    for c in row['balls']))]
            if not bb:continue
            cost=[]
            for t in tt:
                ps=t['points'];pred=np.asarray(ps[-1]['pixel'] if ps else t['initial_pixel'])
                if len(ps)>=2 and ps[-1]['time_s']-ps[-2]['time_s']<=.12:
                    dt=ps[-1]['time_s']-ps[-2]['time_s']
                    vel=(np.asarray(ps[-1]['pixel'])-ps[-2]['pixel'])/dt
                    pred=pred+np.clip(vel*(row['time_s']-ps[-1]['time_s']),-120,120)
                cost.append([distance(pred,b['pixel']) for b in bb])
            costs=np.asarray(cost);ii,jj=linear_sum_assignment(costs)
            for i,j in zip(ii,jj):
                t=tt[i];b=bb[j];ps=t['points'];gap=row['time_s']-ps[-1]['time_s'] if ps else 0
                # No silent recovery of a red identity after a long occlusion.
                if gap>.4 or costs[i,j]>(max(30.,gap*2200) if ps else 22.):continue
                alternatives=sorted(costs[i].tolist())
                ambiguous=len(alternatives)>1 and alternatives[1]-alternatives[0]<5 and costs[i,j]>5
                if ambiguous:t['ambiguities']+=1;continue
                ps.append(dict(time_s=row['time_s'],pixel=b['pixel'],confidence=b['confidence'],
                    pts=row['pts'],time_base=row['time_base'],**({'source_time_origin_s':row['source_time_origin_s']} if 'source_time_origin_s' in row else {}),
                    radius_px=b['radius_px'],frame_index=row['frame_index'],observed=True,
                    interpolated=False,segment_break=not ps or gap>.12))
    return tracks


def contacts(cue,objects,strike):
    candidates=[]
    for obj in objects:
        ps=obj['points'];anchor=obj['initial_pixel'];radius=obj['radius_px']
        for i,p in enumerate(ps):
            if not strike<=p['time_s']<=strike+5:continue
            if distance(p['pixel'],anchor)<max(4.,radius*.45):continue
            after=ps[i:i+3]
            if len(after)<3 or after[-1]['time_s']-p['time_s']>.16:continue
            if not all(distance(a['pixel'],anchor)>max(4.,radius*.45) for a in after):continue
            before=[q for q in cue if strike-.08<=q['time_s']<=p['time_s']+.04 and p['time_s']-q['time_s']<=.32]
            if not before:break
            closest=min(before,key=lambda q:distance(q['pixel'],anchor))
            d=distance(closest['pixel'],anchor);limit=radius+closest['radius_px']+15
            if d<=limit:
                candidates.append(dict(object_id=obj['id'],colour=obj['colour'],time_s=closest['time_s'],
                    target_motion_time_s=p['time_s'],initial_pixel=anchor,cue_pixel=closest['pixel'],
                    centre_distance_px=d,limit_px=limit,object_motion_evidence=after,
                    status='measured_contact_candidate'))
            break
    return sorted(candidates,key=lambda c:(c['time_s'],c['centre_distance_px']))


def draw_segments(image,points,colour):
    for a,b in zip(points,points[1:]):
        if b.get('segment_break') or b['time_s']-a['time_s']>.12:continue
        cv2.line(image,tuple(np.round(a['pixel']).astype(int)),tuple(np.round(b['pixel']).astype(int)),colour,2,cv2.LINE_AA)


def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True)
    p.add_argument('--detections',default='fine');p.add_argument('--output',default='delivery')
    a=p.parse_args();r=a.base
    started=time.perf_counter();cfg=json.loads((r/'config.json').read_text())
    scout=json.loads((r/'shots_scout.json').read_text())
    rows=[json.loads(s) for s in (r/a.detections/'detections.jsonl').read_text().splitlines()]
    out=r/a.output;out.mkdir(exist_ok=True);shots=[]
    for spec in scout:
        sid=spec['id'];folder=out/sid;folder.mkdir(exist_ok=True)
        shot=dict(id=sid,visit_id=cfg['visit_id'],player=cfg['player'],frame=cfg['frame'],
            points=spec['points'],score_after=spec['score_after'],score_time_s=spec['score_time_s'],
            scoring_colour=spec['scoring_colour'],ball_class='red' if spec['scoring_colour']=='red' else 'colour',
            class_evidence='audited_scoring_colour; first-contact identity validated separately',
            ball_class_status='score_derived',
            target_colour=None,target_id=None,target_evidence_status='unresolved',
            adjacency_verified=False,training_eligible=False,issues=[],cue_track=[],target_track=[])
        lo,hi=spec['fine_window'];rr=[x for x in rows if lo<=x['time_s']<=hi]
        if not spec['onset']:
            oo,_=onsets_and_rests(cue_rows(rr))
            candidates=[o for o in oo if spec['previous_score_time_s']<o['time_s']<spec['score_time_s']]
            if not candidates:
                shot['issues'].append('strike_unresolved');shots.append(shot);continue
            spec=dict(spec,onset=max(candidates,key=lambda o:o['time_s']))
            spec['strike_prior_s']=spec['onset']['time_s']
            shot['native_rescue']=True
        cue=cue_track(rr);strike,timing=refine_onset(cue,spec['strike_prior_s'])
        shot.update(strike_time_s=strike,strike_timing_evidence=timing)
        if timing is None:shot['issues'].append('native_strike_unresolved')
        static=[x for x in rr if spec['onset']['static_start_s']-.15<=x['time_s']<=strike-.12 and x.get('view_eligible') is not False]
        if not static:shot['issues'].append('no_causal_pre_frame');shots.append(shot);continue
        # Prefer broad ball visibility, using only this stroke's stationary interval.
        pre=max(static,key=lambda x:(sum(b['confidence']>.5 for b in x['balls']),-x['time_s']))
        from timing import departure_interval
        bracket=departure_interval(rr,pre['time_s'],strike)
        start=strike-.08
        if bracket:
            shot['assembly_strike_time_s']=strike
            strike=bracket['estimate_s'];start=bracket['lower_s']
            shot.update(strike_time_s=strike,strike_timing_evidence=bracket)
        else:shot['issues'].append('causal_departure_bracket_unresolved')
        im,meta=frame_at(cfg['source'],pre['time_s'])
        if abs(meta['time_s']-pre['time_s'])>.001:raise ValueError('Source frame recovery mismatch')
        cv2.imwrite(str(folder/'pre.jpg'),im,[cv2.IMWRITE_JPEG_QUALITY,98])
        shot.update(pre_image=f'{sid}/pre.jpg',pre_image_time_s=meta['time_s'],pre_image_source=meta,
                    pre_image_kind='real_source_frame_no_compositing_no_inpainting',
                    cue_track=[q for q in cue if q['time_s']>=start],
                    ball_inventory=[dict(b) for b in pre['balls']])
        objects=object_tracks(rr,pre);cc=contacts(cue,objects,strike);shot['contact_candidates']=cc
        selected=None
        if cc:
            near=[c for c in cc if c['time_s']<=cc[0]['time_s']+.12]
            if len(near)==1:selected=near[0]
            else:shot['issues'].append('multiple_first_contact_candidates')
        if selected and selected['colour']==shot['scoring_colour']:
            target=next(o for o in objects if o['id']==selected['object_id'])
            shot.update(target_colour=target['colour'],target_id=target['id'],
                        target_evidence_status='observed',contact=selected,target_initial_pixel=target['initial_pixel'],
                        ball_class_status='score_and_observed_contact_agree',
                        target_track=[q for q in target['points'] if q['time_s']>=strike-.08],
                        target_association='same_colour_temporal_assignment_with_ambiguity_rejection')
            if target['ambiguities']:shot['issues'].append('target_assignment_ambiguity')
        elif selected:shot['issues'].append('first_contact_colour_differs_from_scoring_colour')
        else:shot['issues'].append('target_contact_unresolved')
        if any(q['segment_break'] for q in shot['cue_track'][1:]):shot['issues'].append('cue_track_gaps')
        if shot['target_track'] and any(q['segment_break'] for q in shot['target_track'][1:]):shot['issues'].append('target_track_gaps')
        tail=[p for p in shot['cue_track'] if p['time_s']>=hi-.65]
        stopped=len(tail)>=10 and tail[-1]['time_s']-tail[0]['time_s']>=.4 and max(
            distance(p['pixel'],tail[0]['pixel']) for p in tail)<3.
        shot['cue_end_status']='observed_stationary' if stopped else 'not_confirmed_stationary'
        if not stopped:shot['issues'].append('cue_terminal_rest_unconfirmed')
        shot['adjacency_verified']=False  # Set only after complete visit motion/score audit.
        overlay=im.copy();draw_segments(overlay,shot['cue_track'],(0,230,255));draw_segments(overlay,shot['target_track'],(255,100,0))
        if shot.get('target_initial_pixel'):
            pt=tuple(np.round(shot['target_initial_pixel']).astype(int));cv2.circle(overlay,pt,18,(0,0,255),3)
            cv2.putText(overlay,shot['target_id'],(pt[0]+20,pt[1]),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,0,255),2)
        cv2.imwrite(str(folder/'overlay.jpg'),overlay,[cv2.IMWRITE_JPEG_QUALITY,94])
        save(folder/'objects.json',objects)
        save(folder/'shot.json',shot);shots.append(shot)
        print('ASSEMBLED',sid,shot['target_id'],shot['issues'],flush=True)
    link_next_colours(shots)
    errors=validate_shots(shots)
    save(out/'shots.json',shots)
    summary=dict(shots=len(shots),score_total=sum(s['points'] for s in shots),
        actual_pre_images=sum('pre_image' in s for s in shots),
        observed_target_candidates=sum(s['target_evidence_status']=='observed' for s in shots),
        linked_reds=sum(s['next_colour_after_red'] is not None for s in shots),
        training_accepted=0,validation_errors=errors,elapsed_s=time.perf_counter()-started,
        status='awaiting_visual_target_and_adjacency_review',
        trajectory_policy='Observed detector centres only. No interpolation across gaps; no physics completion.')
    save(out/'summary.json',summary)
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
