"""Evidence-driven fallback for strokes omitted by the static-onset gate.

A missing onset or target ID is not a reason to discard a source-visible impact.
The caller supplies a bounded, view-checked source window and a same-view object
inventory. No scoring colour or hand-entered target coordinates select P2.
"""
import copy
from contact_recovery import recover_contact
from event_routes import subsequent_events


def recover_missing_stroke(shot,track,rows,source_rows):
    return recover_contact(shot,track,rows,source_rows,[])


def connect_event_gaps(result):
    """Connect located endpoints while retaining that the intervening path is unknown."""
    nodes=result['points'];edges=[]
    for a,b in zip(nodes,nodes[1:]):
        known=a.get('pixel') is not None and b.get('pixel') is not None
        gaps=[] if not known else [g for g in result['gaps'] if g['window'][0]<b['time_s'] and g['window'][1]>a['time_s']]
        approximate=any(p.get('status')=='cross_view_geometry_candidate' for p in (a,b))
        edge=dict(start=a['name'],end=b['name'],status='event_geometry' if known and not gaps and not approximate else 'unresolved',observed=False,training_mask=False)
        if known and (gaps or approximate):
            edge.update(missing_measurement_display='dashed_unknown_path',path_known=False,
                        note='Endpoint association only; intermediate collisions and path are not observed.')
        edges.append(edge)
    result['edges']=edges
    return result


def refine_source_banks(result,shot,quad,validated_source):
    """Re-evaluate turns with an independently validated continuous source segment.

    Original observations remain immutable. Source additions and their frame
    timestamps are retained separately. Never convert an unknown P2 into a bank.
    """
    result=copy.deepcopy(result)
    source=copy.deepcopy(validated_source)
    if any(not p.get('observed') or not p.get('source_measurement') for p in source):
        raise ValueError('Bank refinement requires source-frame measurements')
    if any(b['time_s']-a['time_s']>.081 for a,b in zip(source,source[1:])):
        raise ValueError('Source bank evidence must be continuous')
    for p in source:p['validated_source_track']=True
    combined={round(p['time_s'],5):p for p in result['accepted_observations']}
    combined.update({round(p['time_s'],5):p for p in source})
    track=[combined[k] for k in sorted(combined)]
    gaps=[dict(window=[a['time_s'],b['time_s']],reasons=['missing_or_rejected_measurements']) for a,b in zip(track,track[1:]) if b['time_s']-a['time_s']>.081]
    # A different camera cannot be repaired by a same-view silhouette segment.
    for gap in result['gaps']:
        if 'camera_interruption' in gap['reasons'] and gap not in gaps:gaps.append(copy.deepcopy(gap))
    later,ambiguous=subsequent_events(track,result['points'][1],result['points'][-1],shot,quad,gaps)
    result['points']=result['points'][:2]+later+result['points'][-1:]
    for i,p in enumerate(result['points']):
        p['name']=f'p{i+1}'
        if p['pixel'] is not None:
            p.update(x=p['pixel'][0],y=p['pixel'][1],x_normalized=p['pixel'][0]/1920,y_normalized=p['pixel'][1]/1080)
    result.update(accepted_observations=track,supplementary_source_observations=source,gaps=gaps,ambiguous_turns=ambiguous)
    if not ambiguous:result['blockers']=[b for b in result['blockers'] if b!='turns_near_observation_boundaries']
    result['complete_candidate']=not result['blockers']
    return connect_event_gaps(result)


def cross_view_projection(source_points,destination_points,query):
    """Auditable projection with leave-one-anchor-out sensitivity (not a truth label)."""
    import cv2
    import numpy as np
    src,dst=np.asarray(source_points,dtype=float),np.asarray(destination_points,dtype=float)
    if len(src)<6 or src.shape!=dst.shape:raise ValueError('At least six matched stationary anchors are required')
    def project(h,p):return cv2.perspectiveTransform(np.asarray(p,dtype=float).reshape(1,-1,2),h)[0]
    h,_=cv2.findHomography(src,dst,0)
    if h is None:raise ValueError('Degenerate camera calibration')
    point=project(h,[query])[0];residual=np.linalg.norm(project(h,src)-dst,axis=1)
    holdouts=[];queries=[]
    for i in range(len(src)):
        hi,_=cv2.findHomography(np.delete(src,i,0),np.delete(dst,i,0),0)
        if hi is None:raise ValueError('Unstable camera calibration')
        holdouts.append(float(np.linalg.norm(project(hi,src[i:i+1])[0]-dst[i])))
        queries.append(project(hi,[query])[0])
    error=max(max(holdouts),float(np.max(np.linalg.norm(np.asarray(queries)-point,axis=1))),8.)
    if not np.all(np.isfinite(point)) or error>80:raise ValueError('Cross-view estimate too unstable to display')
    return dict(pixel=point.tolist(),uncertainty_px=error,status='cross_view_geometry_candidate',observed=False,
                training_mask=False,homography=h.tolist(),anchor_residuals_px=residual.tolist(),
                leave_one_out_errors_px=holdouts,source_pixel=list(query),
                note='Approximate centre-plane projection. Sensitivity is not a calibrated confidence interval.')


def source_start_anchor(rows,inventory,prior):
    """Recover a static start even when the classifier gives white low confidence.

    A colour hint alone is insufficient: require a unique nearby source ball,
    repeated immobility, similar radii and contiguous native timestamps.
    """
    import numpy as np
    from event_routes import observation
    hints=[b for b in inventory if b['colour']=='cue_ball']
    if len(hints)!=1:return None
    hint=hints[0];track=[];stable=[]
    for row in rows:
        if not prior-.8<=row['time_s']<=prior:continue
        balls=[b for b in row['balls'] if b['colour']=='cue_ball' and b.get('source_measurement') and np.linalg.norm(np.asarray(b['pixel'])-hint['pixel'])<max(18,hint.get('radius_px',12)*1.5)]
        if len(balls)!=1:continue
        track.append(observation(row,balls[0]));w=[p for p in track[-10:] if row['time_s']-p['time_s']<=.4]
        if len(w)<4 or w[-1]['time_s']-w[0]['time_s']<.119 or any(b['time_s']-a['time_s']>.081 for a,b in zip(w,w[1:])):continue
        xy=np.asarray([p['pixel'] for p in w]);rr=[p['radius_px'] for p in w]
        if np.max(np.linalg.norm(xy-np.median(xy,axis=0),axis=1))<2.5 and max(rr)/min(rr)<1.3:stable=w
    if not stable:return None
    p=copy.deepcopy(stable[len(stable)//2]);p.update(name='p1',kind='stationary_start',status='source_static_support',training_mask=False,support_times_s=[q['time_s'] for q in stable])
    return p
