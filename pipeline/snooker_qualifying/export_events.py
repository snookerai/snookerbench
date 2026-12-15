"""Reprocess cached qualifying routes into a separate semantic-event release."""
import argparse
import copy
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import time
import cv2
import numpy as np
from event_routes import event_route
from rest_repair import repair_terminal,confirmed_final_stroke
from batch_checks import terminal_search_end


def save(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2))


def dashed_line(image,a,b):
    """Display inferred geometry without creating any measured coordinates."""
    a=np.asarray(a);v=np.asarray(b)-a;length=float(np.linalg.norm(v))
    if length<1:return
    for offset in np.arange(0,length,20):
        p,q=[tuple(np.round(a+v*(d/length)).astype(int)) for d in (offset,min(offset+11,length))]
        cv2.line(image,p,q,(25,25,25),5,cv2.LINE_AA)
        cv2.line(image,p,q,(255,255,255),2,cv2.LINE_AA)


def draw_events(image,result,pot=None):
    nodes={p['name']:p for p in result['points']};gaps=result['gaps'];observations=result['accepted_observations']
    # Unnumbered observations remain visible for auditing coverage, in muted grey.
    for a,b in zip(observations,observations[1:]):
        if b['time_s']-a['time_s']>.081 or any(g['window'][0]<=a['time_s'] and g['window'][1]>=b['time_s'] for g in gaps):continue
        cv2.line(image,tuple(np.round(a['pixel']).astype(int)),tuple(np.round(b['pixel']).astype(int)),(145,145,145),1,cv2.LINE_AA)
    for edge in result['edges']:
        a,b=nodes[edge['start']],nodes[edge['end']]
        if a['pixel'] is None or b['pixel'] is None:continue
        x=np.array(a['pixel']);delta=np.array(b['pixel'])-x;norm=delta@delta
        # Explicit endpoint association across a camera cut is NOT a measured
        # flight. Only exports carrying this uncertainty annotation opt in.
        if edge.get('missing_measurement_display')=='dashed_unknown_path':
            dashed_line(image,x,x+delta)
            continue
        cuts=[];inferred=[];camera_cuts=[]
        for gap in gaps:
            lo,hi=gap['window']
            if lo>=b['time_s'] or hi<=a['time_s']:continue
            endpoints=[min(observations,key=lambda p:abs(p['time_s']-t)) for t in [lo,hi]]
            uv=sorted(float(np.clip((np.array(p['pixel'])-x)@delta/max(norm,1),0,1)) for p in endpoints)
            # Even a nearly stationary gap must remain visibly interrupted.
            if uv[1]-uv[0]<.015:
                centre=sum(uv)/2;uv=[max(0,centre-.008),min(1,centre+.008)]
            cuts.append(uv)
            if 'camera_interruption' in gap['reasons']:camera_cuts.append(uv)
            elif edge['start']=='p1' and edge['end']=='p2':inferred.append(uv)
        start=0
        for lo,hi in sorted(cuts)+[[1,1]]:
            if lo>start:
                p,q=[tuple(np.round(x+u*delta).astype(int)) for u in [start,lo]]
                cv2.line(image,p,q,(25,25,25),5,cv2.LINE_AA);cv2.line(image,p,q,(255,255,255),2,cv2.LINE_AA)
            start=max(start,hi)
        # Missing first-flight observations are a dashed geometric hypothesis.
        # Cuts of camera provenance stay empty even if gap projections overlap.
        merged=[]
        for lo,hi in sorted(inferred):
            if merged and lo<=merged[-1][1]:merged[-1][1]=max(hi,merged[-1][1])
            else:merged.append([lo,hi])
        for lo,hi in merged:
            spans=[(lo,hi)]
            for c,d in camera_cuts:
                spans=[part for a,b in spans for part in [(a,min(b,c)),(max(a,d),b)] if part[1]>part[0]]
            for a,b in spans:dashed_line(image,x+a*delta,x+b*delta)
    for p in result['points']:
        if p['pixel'] is None:continue
        xy=tuple(np.round(p['pixel']).astype(int));color=(0,185,255) if p['kind']=='significant_turn' else (255,255,255)
        cv2.circle(image,xy,6,(20,20,20),-1);cv2.circle(image,xy,4,color,-1)
        label=p['name']+('?' if p['kind']=='significant_turn' else '')
        for c,w in [((0,0,0),5),(color,2)]:cv2.putText(image,label,(xy[0]+10,xy[1]-10),cv2.FONT_HERSHEY_SIMPLEX,.65,c,w,cv2.LINE_AA)
    tail=result.get('terminal_last_observation')
    if tail and not any(p.get("status")=="last_observation_fallback" for p in result["points"]):
        # This endpoint is explicitly not a numbered stop or collision event.
        last_event=max((p['time_s'] for p in result['points'] if p.get('time_s') is not None),default=0)
        for a,b in zip(observations,observations[1:]):
            if a['time_s']>=last_event and b['time_s']-a['time_s']<=.081:
                cv2.line(image,tuple(np.round(a['pixel']).astype(int)),tuple(np.round(b['pixel']).astype(int)),(0,190,255),2,cv2.LINE_AA)
        xy=tuple(np.round(tail['pixel']).astype(int))
        cv2.circle(image,xy,7,(0,190,255),2,cv2.LINE_AA)
        cv2.putText(image,'T',(xy[0]+10,xy[1]-10),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,190,255),2,cv2.LINE_AA)
    if pot and len(pot.get('points',[]))==2:
        q=[tuple(np.round(p['pixel']).astype(int)) for p in pot['points']]
        cv2.line(image,q[0],q[1],(255,180,0),2,cv2.LINE_AA)
        for point,xy in zip(pot['points'],q):
            cv2.circle(image,xy,4,(255,180,0),-1)
            cv2.putText(image,point['name'],(xy[0]+10,xy[1]+18),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,180,0),1,cv2.LINE_AA)
    return image


def draw_target_marker(image,result,shot):
    target=((result.get('contact_recovery') or {}).get('target') or {}).get('pixel') or shot.get('target_initial_pixel')
    if target:cv2.circle(image,tuple(np.round(target).astype(int)),18,(0,0,255),2)
    return image


def run(manifest,out):
    start=time.perf_counter();out.mkdir(parents=True,exist_ok=False);datasets=[];flat=[];labels=[];errors=[];hashes={}
    for spec in json.loads(manifest.read_text()):
        alias=spec['alias'];oldfile=Path(spec['routes']);old=json.loads(oldfile.read_text());shots=json.loads(Path(spec['shots']).read_text())
        comparison_file=Path(spec['comparison_routes']) if spec.get('comparison_routes') else oldfile
        comparison={r['id']:r for r in json.loads(comparison_file.read_text())}
        with gzip.open(spec['cache'],'rt') as f:cache=json.load(f)
        rows=cache['rows'];quad=cache['config']['table_corners'];byid={s['id']:s for s in shots};results=[]
        preserved={r['id']:r for r in json.loads(Path(spec['repair_baseline']).read_text())} if spec.get('repair_baseline') else {}
        hashes[alias]=hashlib.sha256(oldfile.read_bytes()).hexdigest();dest=out/alias;dest.mkdir()
        for previous in old:
            baseline=comparison[previous['id']]
            s=byid[previous['id']];track=previous.get('observed_cue_track',[])
            rr=[r for r in rows if track and track[0]['time_s']-1.6<=r['time_s']<=track[-1]['time_s']+.01]
            route=event_route(track,s,quad,rr) if track else event_route([],s,quad)
            if previous['id'] in preserved:
                route=copy.deepcopy(preserved[previous['id']]['event_route'])
                if route['points'] and route['points'][0]['pixel'] is None:
                    from event_routes import stationary_anchor
                    anchor,support=stationary_anchor(track,s,rr)
                    if anchor['pixel'] is not None:
                        anchor.update(x=anchor['pixel'][0],y=anchor['pixel'][1],
                                      x_normalized=anchor['pixel'][0]/1920,y_normalized=anchor['pixel'][1]/1080)
                        route['points'][0]=anchor
                        route['start_supplementary_observations']=support
                        route['blockers']=[b for b in route['blockers'] if b!='stationary_start_unresolved']
            bound=terminal_search_end(s,shots,rows,route)
            idx=shots.index(s)
            static_end=None
            if idx+1<len(shots) and shots[idx+1].get('strike_time_s') is None:
                static_end=min(rows[-1]['time_s']+.001,bound+1)
            route=repair_terminal(route,rows,bound,confirmed_final_stroke(s,shots,spec.get("frame_end_evidence")),static_tail_end=static_end)
            from endpoint_supplement import supplement_cached_endpoints
            route=supplement_cached_endpoints(route,s,shots,rows)
            # Rebuild edges after restoring previously missing endpoints.
            from corner_refinement import connect_event_gaps
            connect_event_gaps(route)
            result={k:previous.get(k) for k in ['id','visit_id','target_id','target_colour','ball_class','next_shot_id',
                    'next_colour_after_red','scoring_colour','score_time_s','strike_time_s','target_uid','target_review_status',
                    'target_pot_line','input_time_s','input_review_status','next_colour_status']}
            result.update(training_eligible=False,cue_points=route['points'],cue_edges=route['edges'],event_route=route,
                          user_feedback_case=s['id'] in spec.get('review_shot_ids',[]),
                          comparison=dict(old_points=sum(p['pixel'] is not None for p in baseline['cue_points']),
                                          semantic_baseline='event_route' in baseline,source_file=str(comparison_file),
                                          event_slots=len(route['points']),
                                          positioned_points=sum(p['pixel'] is not None for p in route['points'])))
            if spec.get('recover_missing_contacts'):
                if previous['id'] in preserved:
                    original=preserved[previous['id']]
                    for key in ('target_id','target_colour','ball_class','target_uid','target_review_status','target_pot_line','contact_recovery','contact_recovery_attempt'):
                        if key in original:result[key]=copy.deepcopy(original[key])
                from batch_contact import recover_missing
                result=recover_missing(result,s,previous,rows,cache['config'],search_end=bound)
                route=result['event_route']
                result['comparison'].update(positioned_points=sum(p['pixel'] is not None for p in route['points']))
                s=dict(s,**{k:result[k] for k in ('target_id','target_colour','ball_class')})
            folder=dest/s['id'];folder.mkdir();inputpath=oldfile.parent/s['id']/'input.jpg'
            if track and inputpath.exists():
                shutil.copy2(inputpath,folder/'input.jpg')
                before_name='after.jpg' if 'event_route' in baseline else 'polyline.jpg'
                shutil.copy2(comparison_file.parent/s['id']/before_name,folder/'before.jpg')
                image=cv2.imread(str(inputpath));draw_events(image,route,result.get('target_pot_line'))
                draw_target_marker(image,result,s)
                cv2.imwrite(str(folder/'after.jpg'),image,[cv2.IMWRITE_JPEG_QUALITY,93]);result['input_image']=f'{s["id"]}/input.jpg'
            if track:
                pp=route['points']
                if pp[0]['kind']!='stationary_start' or pp[1]['kind']!='first_contact':errors.append([alias,s['id'],'event_semantics'])
                if sum(p['kind']=='first_contact' for p in pp)!=1:errors.append([alias,s['id'],'first_contact_multiplicity'])
                located=[p for p in pp if p['time_s'] is not None]
                if any(a['time_s']>=b['time_s'] for a,b in zip(located,located[1:])):errors.append([alias,s['id'],'event_time_order'])
                for j,p in enumerate(pp):
                    if p['name']!=f'p{j+1}' or p.get('training_mask') is not False:errors.append([alias,s['id'],'unsafe_event_label'])
            for p in route['points']:
                flat.append(dict(video=alias,shot_id=s['id'],name=p['name'],kind=p['kind'],time_s=p.get('time_s'),
                                 x=p['pixel'][0] if p['pixel'] else None,y=p['pixel'][1] if p['pixel'] else None,
                                 status=p['status'],observed=p['observed'],training_mask=False))
            labels.append(dict(video=alias,shot_id=s['id'],visit_id=s['visit_id'],ball_class=s.get('ball_class'),
                               target_colour=s.get('target_colour'),target_id=s.get('target_id'),scoring_colour=s.get('scoring_colour'),
                               next_shot_id=s.get('next_shot_id'),next_colour_after_red=s.get('next_colour_after_red'),
                               next_colour_status=s.get('next_colour_status'),training_eligible=False))
            save(folder/'route.json',result);results.append(result)
        if spec.get('recover_missing_contacts'):
            # A changed target must update BOTH JSON and CSV next-colour labels.
            from labels import link_next_colours
            linked=[]
            for r in results:
                s=byid[r['id']]
                linked.append(dict(s,**{k:r.get(k) for k in ('target_id','target_colour','ball_class')},
                    target_evidence_status='observed' if r.get('contact_recovery') else s.get('target_evidence_status')))
            link_next_colours(linked)
            recovered_ids={r['id'] for r in results if r.get('contact_recovery')}
            label_by_id={x['shot_id']:x for x in labels if x['video']==alias}
            for r,s in zip(results,linked):
                if s.get('next_colour_after_red') and s.get('next_shot_id') in recovered_ids:
                    s['next_colour_status']='source_motion_candidate_next_stroke'
                for key in ('next_shot_id','next_colour_after_red','next_colour_status'):
                    r[key]=s.get(key);label_by_id[r['id']][key]=s.get(key)
                save(dest/r['id']/'route.json',r)
        summary=dict(shots=len(results),processed=sum(bool(r.get('input_image')) for r in results),
                     old_points=sum(r['comparison']['old_points'] for r in results),
                     event_slots=sum(len(r['cue_points']) for r in results),
                     positioned_event_points=sum(r['comparison']['positioned_points'] for r in results),
                     first_contacts_located=sum(any(p['kind']=='first_contact' and p['pixel'] is not None for p in r['cue_points']) for r in results),
                     stationary_starts_located=sum(any(p['kind']=='stationary_start' and p['pixel'] is not None for p in r['cue_points']) for r in results),
                     rests_located=sum(any(p['kind']=='rest' and p['pixel'] is not None for p in r['cue_points']) for r in results),
                     complete_structure_candidates=sum(r['event_route']['complete_candidate'] for r in results),
                     suspect_observations=sum(len(r['event_route']['suspect_observations']) for r in results),
                     blockers=dict(Counter(b for r in results for b in r['event_route']['blockers'])))
        save(dest/'routes.json',results);save(dest/'summary.json',summary)
        datasets.append(dict(alias=alias,title=spec['title'],routes=results,summary=summary));print(alias,json.dumps(summary),flush=True)
    for name,data in [('event_points.csv',flat),('labels.csv',labels)]:
        with (out/name).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    save(out/'summary.json',dict(datasets={d['alias']:d['summary'] for d in datasets},wall_seconds=time.perf_counter()-start,
                                model_inference_calls=0,source_route_hashes=hashes,independently_validated_accuracy=None))
    save(out/'validation.json',dict(errors=errors,event_rows=len(flat),shot_rows=len(labels),
                                   note='Structural and provenance checks, not independent geometry accuracy.'))
    if errors:raise ValueError(errors)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--manifest',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(args.manifest,args.output)
