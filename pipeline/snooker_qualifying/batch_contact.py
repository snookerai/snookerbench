"""Bounded source-frame fallback for missing P2 in arbitrary audited visits."""
import copy
import cv2
import numpy as np
from contact_recovery import recover_contact
from contact_source import proposals
from recover_contacts import apply_recovery, local_id
from corner_refinement import connect_event_gaps


def measured_pocket_candidates(shot, rows, quad):
    """Evaluate every plausible seed; unknown target identity must not gate motion."""
    from target_routes import outgoing_target
    candidates=[]
    for index, seed in enumerate(shot.get('ball_inventory', [])):
        if seed['colour']=='cue_ball' or seed.get('confidence',0)<.5 or seed.get('proposal_method'):
            continue
        hypothesis=dict(shot,target_id=f'local-seed-{index}',target_colour=seed['colour'],
                        target_initial_pixel=seed['pixel'])
        for motion in outgoing_target(hypothesis,rows,quad)['hypotheses']:
            candidates.append(dict(seed=index,hypothesis=motion))
    return candidates


def contact_window(shot,points,config,search_end=None,seconds=2):
    strike=shot['strike_time_s']
    windows=[w for w in config['windows'] if w[0]<=strike<=w[1]]
    if not windows:return None
    w=windows[0];lo=max(w[0],strike-.6);hi=min(w[1],strike+seconds)
    later=[p['time_s'] for p in points[2:] if p.get('time_s') is not None]
    if later:hi=min(hi,min(later))
    if search_end is not None:hi=min(hi,search_end)
    return (lo,hi) if hi>strike else None


def recover_missing(result, shot, previous, rows, config, search_end=None):
    if not any(p.get('kind')=='first_contact' and p.get('pixel') is None for p in result['cue_points']):return result
    if shot.get('strike_time_s') is None or not shot.get('ball_inventory'):
        return _recover_missing(result,shot,previous,rows,config,search_end,2)
    first=contact_window(shot,result['cue_points'],config,search_end,2)
    extended=contact_window(shot,result['cue_points'],config,search_end,6)
    result=_recover_missing(result,shot,previous,rows,config,search_end,2)
    if result['cue_points'][1]['pixel'] is None and extended and extended!=first:
        result=_recover_missing(result,shot,previous,rows,config,search_end,6)
        result['contact_recovery_attempt']['short_window_attempted']=list(first) if first else None
    return result


def _recover_missing(result, shot, previous, rows, config, search_end,seconds):
    points = result['cue_points']
    if len(points) < 2 or points[1]['pixel'] is not None:
        return result
    if shot.get('strike_time_s') is None or not shot.get('ball_inventory'):
        result['contact_recovery_attempt'] = dict(status='missing_strike_or_inventory')
        return result
    from video import frames
    from probe_fields import bob
    from camera_gate import view_score
    strike = shot['strike_time_s']
    track = previous.get('observed_cue_track', [])
    # Only decode the local contact interval, not the whole visit a second time.
    window=contact_window(shot,points,config,search_end,seconds)
    if window is None:
        result['contact_recovery_attempt']=dict(status='no_safe_contact_window');return result
    lo,hi=window
    rr = [r for r in rows if lo <= r['time_s'] <= hi]
    source_rows = []
    quad = np.asarray(config['table_corners'], np.float32)
    x0=max(0,int(quad[:,0].min())-25); x1=min(1920,int(quad[:,0].max())+25)
    y0=max(0,int(quad[:,1].min())-25); y0-=y0%2; y1=min(1080,int(quad[:,1].max())+25)
    cached=result.get('contact_recovery_attempt',{})
    reusable=(cached.get('source')==config['source'] and cached.get('source_rows') and
              cached.get('window',[None])[0]==lo)
    decode_start=lo
    if reusable:
        source_rows=[copy.deepcopy(r) for r in cached['source_rows'] if lo<=r['time_s']<=hi]
        cut=cached.get('recovery',{}).get('camera_cut_s')
        if cut is not None:
            rr.append(dict(time_s=cut,view_eligible=False,balls=[]));decode_start=hi+1
        else:decode_start=cached['window'][1]+.00001
    if decode_start<hi:
        for image, meta in frames(config['source'], decode_start, hi):
            eligible = view_score(image,config['table_corners']) >= config['view_min_iou']
            if not eligible:
                if meta['time_s'] >= strike-.1:
                    rr.append(dict(meta,view_eligible=False,balls=[])); break
                continue
            balls = proposals(bob(image[y0:y1,x0:x1],0),[x0,y0,x1,y1])
            balls = [b for b in balls if cv2.pointPolygonTest(quad,tuple(b['pixel']),False)>=0]
            source_rows.append(dict(meta,balls=balls,source_field=0,box=[x0,y0,x1,y1]))
    # Measured object trajectories are additional hypotheses, never a pocket-only ray.
    pocket_rows=[r for r in rows if strike-.12<=r['time_s']<=hi]
    pockets=measured_pocket_candidates(shot,pocket_rows,config['table_corners'])
    bounded_track=[p for p in track if lo<=p['time_s']<=hi]
    rec = recover_contact(dict(shot,contact_search_end_s=hi),bounded_track,sorted(rr,key=lambda r:r['time_s']),source_rows,pockets)
    if rec.get('contact'):
        times=[p['time_s'] for p in points[2:] if p.get('time_s') is not None]
        if ((points[0].get('time_s') is not None and rec['contact']['time_s']<=points[0]['time_s'])
                or times and rec['contact']['time_s']>=min(times)):
            rec['rejected_event_order_contact']=rec['contact']; rec['contact']=None
    audit=dict(version='endpoint-supplement-v2',decoded_source_frames=len(source_rows),window=[lo,hi],recovery=rec,pocket_candidates=pockets,
               source=config['source'],source_rows=source_rows)
    if rec.get('contact'):
        comparison=copy.deepcopy(result['comparison'])
        result=apply_recovery(result,rec,local_id(dict(shot,target_id=None),rec['contact']['target_seed_index']))
        result['comparison']=comparison
        connect_event_gaps(result['event_route'])
        result['cue_edges']=copy.deepcopy(result['event_route']['edges'])
        audit['status']='recovered_candidate'
    else:
        audit['status']='unresolved_after_source_motion_check'
    result['contact_recovery_attempt']=audit
    return result
