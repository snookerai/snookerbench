"""Export reviewed source tracks as p1...pn lines and q1-q2 pot candidates."""
import argparse
import csv
import json
import shutil
from pathlib import Path
import cv2
import numpy as np
from assemble import cue_track
from routes import cue_polyline,target_pot_line,holdout_check,bound_shot_track,retain_departure_anchor
from scan_scores import save
from target_routes import outgoing_target


def draw(image,route,pot):
    nodes={p['name']:p for p in route['points']}
    for edge in route['edges']:
        a=np.array(nodes[edge['start']]['pixel']);b=np.array(nodes[edge['end']]['pixel'])
        if edge['status']=='unresolved':continue
        colour=(0,170,255) if edge['status']=='inferred' else (255,255,255)
        if edge['status']=='inferred':
            length=np.linalg.norm(b-a);steps=max(2,int(length/9))
            for i in range(0,steps,2):
                x=a+(b-a)*i/steps;y=a+(b-a)*min(i+1,steps)/steps
                cv2.line(image,tuple(np.round(x).astype(int)),tuple(np.round(y).astype(int)),colour,3,cv2.LINE_AA)
        else:
            cv2.line(image,tuple(np.round(a).astype(int)),tuple(np.round(b).astype(int)),(20,20,20),6,cv2.LINE_AA)
            cv2.line(image,tuple(np.round(a).astype(int)),tuple(np.round(b).astype(int)),colour,3,cv2.LINE_AA)
    for p in route['points']:
        x,y=np.round(p['pixel']).astype(int);cv2.circle(image,(x,y),5,(255,255,255),-1)
        for c,w in [((0,0,0),5),((255,255,255),2)]:
            cv2.putText(image,p['name'],(x+10,y-10),cv2.FONT_HERSHEY_SIMPLEX,.6,c,w,cv2.LINE_AA)
    if pot['points']:
        q=np.round([p['pixel'] for p in pot['points']]).astype(int)
        cv2.line(image,tuple(q[0]),tuple(q[1]),(255,180,0),3,cv2.LINE_AA)
        for p,xy in zip(pot['points'],q):
            cv2.circle(image,tuple(xy),6,(255,180,0),-1)
            cv2.putText(image,p['name'],tuple(xy+[12,20]),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,180,0),2)


def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True)
    p.add_argument('--shots',default='final');p.add_argument('--detections',default='recovered_v2')
    p.add_argument('--output',default='routes_v2');a=p.parse_args();b=a.base;source=b/a.shots
    out=b/a.output;out.mkdir(exist_ok=False)
    cfg=json.loads((b/'config.json').read_text());shots=json.loads((source/'shots.json').read_text())
    rows=[json.loads(line) for line in (b/a.detections/'detections.jsonl').open()]
    specs={x['id']:x for x in json.loads((b/'shots_scout.json').read_text())}
    results=[];flat=[]
    for shot_index,s in enumerate(shots):
        if not s.get('pre_image') or not s.get('strike_time_s'):
            results.append(dict(id=s['id'],visit_id=s['visit_id'],target_id=None,target_colour=None,
                ball_class=s['ball_class'],ball_class_status=s.get('ball_class_status'),scoring_colour=s['scoring_colour'],
                next_colour_after_red=s.get('next_colour_after_red'),next_shot_id=s.get('next_shot_id'),
                score_time_s=s['score_time_s'],training_eligible=False,target_review_status='unresolved',
                cue_points=[],cue_edges=[],gap_cases=[],target_pot_line={'points':[],'status':'unresolved'},
                comparison={k:0 for k in ['before_observed_points','after_observed_points','before_gaps','after_gaps','inferred_gaps','unresolved_gaps']},
                status='strike_or_causal_input_unresolved',issues=s['issues']))
            continue
        lo,hi=specs[s['id']]['fine_window'];rr=[r for r in rows if lo<=r['time_s']<=hi]
        start=(s.get('strike_timing_evidence') or {}).get('lower_s',s['strike_time_s']-.08)
        original={p['time_s']:p for p in s['cue_track']}
        candidates=[p for p in cue_track(rr) if start<=p['time_s']<=hi]
        # Pixel recovery supplements missing timestamps; it must never replace
        # or delete an already exported source observation.
        combined={p['time_s']:p for p in candidates if p['time_s'] not in original}
        combined.update(original);recovered=[combined[t] for t in sorted(combined)]
        recovered=retain_departure_anchor(recovered,rr,s.get('strike_timing_evidence'))
        next_strike=(shots[shot_index+1].get('strike_time_s') or shots[shot_index+1]['score_time_s']-5) if shot_index+1<len(shots) else None
        recovered,end_audit=bound_shot_track(recovered,s['strike_time_s'],next_strike)
        baseline_track,_=bound_shot_track(s['cue_track'],s['strike_time_s'],next_strike)
        if next_strike is not None:rr=[r for r in rr if r['time_s']<next_strike-.12]
        s=dict(s,camera_interruptions=[r['time_s'] for r in rr if r.get('view_eligible') is False])
        if end_audit['status']=='own_sustained_rest_observed':s['cue_end_status']='observed_stationary'
        target_recovery=outgoing_target(s,rr,cfg['table_corners'])
        route=cue_polyline(recovered,s,cfg['table_corners']);pot=target_pot_line(s,cfg['table_corners'])
        if not pot['points'] and target_recovery['status']=='unique_observed_pocket_ray':
            hypothesis=target_recovery['hypotheses'][0]
            candidate=target_pot_line(dict(s,target_track=hypothesis['points']),cfg['table_corners'])
            if candidate['points']:
                pot=candidate;pot['association_method']='source_centres_associated_by_unique_pocket_ray'
        baseline=cue_polyline(baseline_track,s,cfg['table_corners'])
        folder=out/s['id'];folder.mkdir()
        inputpath=source/s.get('clean_pre_image',s['pre_image'])
        shutil.copy2(inputpath,folder/'input.jpg')
        image=cv2.imread(str(inputpath));draw(image,route,pot)
        if s.get('target_initial_pixel'):cv2.circle(image,tuple(np.round(s['target_initial_pixel']).astype(int)),18,(0,0,255),2)
        cv2.imwrite(str(folder/'polyline.jpg'),image,[cv2.IMWRITE_JPEG_QUALITY,94])
        result=dict(id=s['id'],visit_id=s['visit_id'],target_id=s['target_id'],target_colour=s['target_colour'],
            target_identification_method=s.get('target_identification_method','automatic_contact_candidate_pending_review'),ball_class=s['ball_class'],
            ball_class_status=s.get('ball_class_status'),issues=s.get('issues',[]),
            next_colour_after_red=s['next_colour_after_red'],input_image=f'{s["id"]}/input.jpg',
            next_shot_id=s.get('next_shot_id'),target_uid=s.get('target_uid'),scoring_colour=s.get('scoring_colour'),
            score_time_s=s['score_time_s'],strike_time_s=s['strike_time_s'],training_eligible=False,
            target_review_status=s.get('target_review_status','assistant_reviewed_pending_independent_validation'),
            input_time_s=s.get('clean_pre_image_time_s',s['pre_image_time_s']),
            input_review_status=s.get('clean_pre_review_status','real_pre_image_not_certified_occlusion_free'),
            strike_timing_evidence=s.get('strike_timing_evidence'),
            cue_points=route['points'],cue_edges=route['edges'],gap_cases=route['gaps'],target_pot_line=pot,
            observed_cue_track=recovered,target_recovery=target_recovery,end_audit=end_audit,
            holdout_check=holdout_check(recovered,cfg['table_corners']),
            comparison=dict(before_observed_points=len(baseline_track),after_observed_points=len(recovered),
                before_gaps=len(baseline['gaps']),after_gaps=len(route['gaps']),
                inferred_gaps=sum(g['status']=='inferred_candidate' for g in route['gaps']),
                unresolved_gaps=sum(g['status']=='unresolved' for g in route['gaps'])),
            model_service_calls=0,automatic_geometry_ground_truth=False)
        save(folder/'route.json',result);results.append(result)
        for point in route['points']:flat.append(dict(shot_id=s['id'],name=point['name'],x=point['x'],y=point['y'],time_s=point['time_s'],status=point['status']))
        print('ROUTE',s['id'],len(route['points']),pot['status'],result['comparison'],flush=True)
    summary=dict(shots=len(results),target_ids_resolved=sum(s['target_id'] is not None for s in results),
        pot_line_candidates=sum(bool(s['target_pot_line']['points']) for s in results),
        cue_keypoints=sum(len(s['cue_points']) for s in results),
        **{k:sum(s['comparison'][k] for s in results) for k in results[0]['comparison']},
        model_service_calls=0,note='Geometry output candidates, source recovery and inferred gaps are separately recorded.')
    save(out/'routes.json',results);save(out/'summary.json',summary);save(out/'source_config.json',cfg)
    with (out/'cue_points.csv').open('w') as f:
        w=csv.DictWriter(f,list(flat[0]) if flat else ['shot_id','name','x','y','time_s','status']);w.writeheader();w.writerows(flat)
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
