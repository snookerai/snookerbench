"""Ordered cue keypoints and evidence-gated geometric gap candidates.

Only local numeric geometry is used. Estimates stay distinct from source
observations; unresolved intervals never become silently connected edges.
"""
import math
import numpy as np
import cv2


def rdp(xy,epsilon=4.):
    xy=np.asarray(xy,float)
    if len(xy)<3:return list(range(len(xy)))
    v=xy[-1]-xy[0];norm=float(v@v)
    q=xy[0]+np.clip(((xy-xy[0])@v)/max(norm,1e-12),0,1)[:,None]*v
    ds=np.linalg.norm(xy-q,axis=1);j=int(np.argmax(ds))
    if ds[j]<=epsilon or j in (0,len(xy)-1):return [0,len(xy)-1]
    return rdp(xy[:j+1],epsilon)[:-1]+[j+k for k in rdp(xy[j:],epsilon)]


def pockets(quad):
    q=np.asarray(quad,np.float32)
    h=cv2.getPerspectiveTransform(np.array([[0,0],[1,0],[1,2],[0,2]],np.float32),q)
    uv=np.array([[[0,0],[1,0],[0,1],[1,1],[0,2],[1,2]]],np.float32)
    xy=cv2.perspectiveTransform(uv,h)[0]
    return [dict(id=n,pixel=p.tolist()) for n,p in zip(['top_left','top_right','middle_left','middle_right','bottom_left','bottom_right'],xy)]


def bridge(left,right,support,quad,obstacles=(),contact_times=(),target_verified=False,max_gap=.64):
    t0,t1=left['time_s'],right['time_s'];duration=t1-t0;reasons=[]
    if not target_verified:reasons.append('target_identity_unresolved')
    if not .04<duration<=max_gap:reasons.append('gap_outside_supported_duration')
    if any(t0-.16<=t<=t1+.16 for t in contact_times):reasons.append('possible_contact_inside_gap')
    if sum(p['time_s']<=t0 for p in support)<3 or sum(p['time_s']>=t1 for p in support)<3:
        reasons.append('insufficient_two_sided_support')
    if reasons:return dict(status='unresolved',reasons=reasons,window=[t0,t1],points=[])
    a,b=np.array(left['pixel']),np.array(right['pixel'])
    tt=np.array([p['time_s'] for p in support]);u=(tt-t0)/duration
    basis=np.c_[u*(1-u),u*(1-u)*(u-.5)];base=a+u[:,None]*(b-a)
    yy=np.array([p['pixel'] for p in support]);init=np.linalg.lstsq(basis,yy-base,rcond=None)[0]
    coef=init
    for _ in range(8):
        residual=base+basis@coef-yy
        weights=(1+np.sum(residual**2,axis=1)/1.5**2)**(-.25)
        coef=np.linalg.lstsq(basis*weights[:,None],(yy-base)*weights[:,None],rcond=None)[0]
    res=np.linalg.norm(base+basis@coef-yy,axis=1)
    times=np.arange(t0+.04,t1-.001,.04);v=(times-t0)/duration
    curve=a+v[:,None]*(b-a)+np.c_[v*(1-v),v*(1-v)*(v-.5)]@coef
    altcoef=np.linalg.lstsq(basis[:,:1],yy-base,rcond=None)[0]
    alt=a+v[:,None]*(b-a)+(v*(1-v))[:,None]@altcoef
    disagreement=float(np.max(np.linalg.norm(curve-alt,axis=1))) if len(curve) else 0.
    p90=float(np.quantile(res,.9))
    if p90>4:reasons.append('two_sided_fit_residual')
    if disagreement>8:reasons.append('alternative_model_disagreement')
    polygon=np.asarray(quad,np.float32)
    if any(cv2.pointPolygonTest(polygon,tuple(map(float,p)),True)<15 for p in curve):
        reasons.append('possible_hidden_cushion_contact')
    radius=float(left.get('radius_px',12))
    if any(np.linalg.norm(p-np.asarray(o['pixel']))<radius+o.get('radius_px',12)+8 for p in curve for o in obstacles):
        reasons.append('possible_hidden_object_contact')
    if len(curve)>1:
        allxy=np.vstack([a,curve,b]);vel=np.diff(allxy,axis=0)/.04
        if np.max(np.linalg.norm(vel,axis=1))>2600:reasons.append('implausible_speed')
    return dict(status='inferred_candidate' if not reasons else 'unresolved',reasons=reasons,
        window=[t0,t1],support_residual_p90_px=p90,model_disagreement_max_px=disagreement,
        method='two_sided_endpoint_constrained_cubic_with_quadratic_check',
        assumptions=['no hidden contact','same camera','known target identity'],
        points=[dict(time_s=float(t),pixel=p.tolist(),observed=False,interpolated=True,
                     status='geometric_gap_estimate',training_mask=False) for t,p in zip(times,curve)] if not reasons else [])


def simplify_segment(points,epsilon=4.,forced_times=()):
    if not points:return []
    xy=np.array([p['pixel'] for p in points]);smooth=xy.copy()
    for i in range(1,len(xy)-1):smooth[i]=np.median(xy[i-1:i+2],axis=0)
    anchors=sorted({0,len(points)-1}|{min(range(len(points)),key=lambda i:abs(points[i]['time_s']-t))
                    for t in forced_times if points[0]['time_s']<=t<=points[-1]['time_s']})
    inds=sorted({a+i for a,b in zip(anchors,anchors[1:]) for i in rdp(smooth[a:b+1],epsilon)}) or [0]
    return [dict(points[i],pixel=smooth[i].tolist(),measured_pixel=points[i]['pixel'],
                 status='fitted_to_observed_centres' if points[i].get('observed',True) else 'geometric_gap_estimate') for i in inds]


def cue_polyline(track,shot,quad):
    if not track:return dict(points=[],edges=[],gaps=[])
    # Retain one measured stationary start/end, rather than a cloud of jitter.
    pp=list(track)
    anchor=np.array(pp[0]['pixel']);start=0
    while start+1<len(pp) and np.linalg.norm(np.array(pp[start+1]['pixel'])-anchor)<2.5:start+=1
    pp=pp[start:]
    stop=len(pp)-1;end=np.array(pp[-1]['pixel'])
    while stop>0 and np.linalg.norm(np.array(pp[stop-1]['pixel'])-end)<2.5:stop-=1
    pp=pp[:max(stop+1,2)]
    pieces=[];current=[];gaps=[]
    contact=shot.get('contact',{}).get('time_s')
    if contact is None and shot.get('target_initial_pixel') and pp:
        early=[p for p in pp if p['time_s']<=shot['strike_time_s']+3]
        if early:
            nearest=min(early,key=lambda p:np.linalg.norm(np.array(p['pixel'])-shot['target_initial_pixel']))
            if np.linalg.norm(np.array(nearest['pixel'])-shot['target_initial_pixel'])<60:contact=nearest['time_s']
    contacts=[] if contact is None else [contact]
    for i,p in enumerate(pp):
        if current and (p['time_s']-current[-1]['time_s']>.081 or
                        any(current[-1]['time_s']<t<p['time_s'] for t in shot.get('camera_interruptions',[]))):
            left=current[-1];t0,t1=left['time_s'],p['time_s']
            support=[q for q in pp if t0-.24-1e-6<=q['time_s']<=t0+1e-6 or t1-1e-6<=q['time_s']<=t1+.24+1e-6]
            objs=[o for o in shot['ball_inventory'] if o['colour']!='cue_ball' and o['confidence']>.5]
            gap=bridge(left,p,support,quad,objs,contacts,shot['target_id'] is not None)
            if any(t0<t<t1 for t in shot.get('camera_interruptions',[])):
                gap.update(status='unresolved',reasons=['camera_interruption'],points=[])
            gaps.append(gap)
            if gap['status']=='inferred_candidate':current+=gap['points']
            else:pieces.append(current);current=[]
        current.append(p)
    if current:pieces.append(current)
    nodes=[];edges=[]
    anchors=contacts+[t for g in gaps if g['status']=='inferred_candidate' for t in g['window']]
    for part in pieces:
        selected=simplify_segment(part,forced_times=anchors)
        for j,node in enumerate(selected):
            node=dict(node,name=f'p{len(nodes)+1}',kind='path_sample')
            if contact is not None and abs(node['time_s']-contact)<.041:
                node['kind']='target_contact_nearest_observation';node['contact_verified']=False
            if not nodes:
                lower=(shot.get('strike_timing_evidence') or {}).get('lower_s')
                node['kind']='stationary_start' if lower is not None and node['time_s']<=lower+.001 else 'observed_start'
            if j and nodes:
                t0=nodes[-1]['time_s'];t1=node['time_s']
                inferred=any(g['status']=='inferred_candidate' and g['window'][0]<t1 and g['window'][1]>t0 for g in gaps)
                edges.append(dict(start=nodes[-1]['name'],end=node['name'],status='inferred' if inferred else 'observed_fit'))
            elif nodes:edges.append(dict(start=nodes[-1]['name'],end=node['name'],status='unresolved'))
            nodes.append(node)
    if nodes:nodes[-1]['kind']='rest_end' if shot.get('cue_end_status')=='observed_stationary' else 'observed_end'
    for node in nodes:
        node['x'],node['y']=node['pixel'];node['x_normalized']=node['x']/1920;node['y_normalized']=node['y']/1080
    return dict(points=nodes,edges=edges,gaps=gaps,complete_candidate=not any(e['status']=='unresolved' for e in edges),
                note='Polyline labels fit the observed shot; not a pre-shot prediction model.')


def retain_departure_anchor(track,rows,bracket):
    """Keep the measured stationary anchor even below the tracking threshold."""
    if not bracket or 'lower_s' not in bracket:return track
    t=bracket['lower_s']
    if any(abs(p['time_s']-t)<1e-6 for p in track):return track
    for row in rows:
        if abs(row['time_s']-t)>1e-6 or row.get('view_eligible') is False:continue
        matches=[p for p in row['balls'] if p['colour']=='cue_ball' and p['confidence']>=.25 and
                 np.linalg.norm(np.asarray(p['pixel'])-bracket['last_static']['pixel'])<.1]
        if len(matches)!=1:return track
        ball=matches[0]
        point={k:row[k] for k in ['time_s','frame_index','pts','time_base']}
        point.update(pixel=ball['pixel'],radius_px=ball['radius_px'],confidence=ball['confidence'],
                     observed=True,interpolated=False,proposal_method='causal_stationary_anchor_from_source_detector')
        if 'source_time_origin_s' in row:point['source_time_origin_s']=row['source_time_origin_s']
        return sorted([point]+track,key=lambda p:p['time_s'])
    return track


def bound_shot_track(track,strike,next_strike=None):
    """Exclude the next stroke and stop at this stroke's witnessed rest."""
    end=next_strike-.12 if next_strike is not None else float('inf')
    pp=[p for p in track if p['time_s']<end]
    for i,p in enumerate(pp):
        if p['time_s']<strike+.8:continue
        window=[q for q in pp[i:] if q['time_s']<=p['time_s']+.64+1e-6]
        if len(window)<13 or window[-1]['time_s']-p['time_s']<.56:continue
        if any(b['time_s']-a['time_s']>.081 for a,b in zip(window,window[1:])):continue
        xy=np.array([q['pixel'] for q in window])
        if np.max(np.linalg.norm(xy-np.median(xy,axis=0),axis=1))<2.5:
            return pp[:i+len(window)],dict(status='own_sustained_rest_observed',time_s=p['time_s'],
                witnessed_until_s=window[-1]['time_s'],next_strike_guard_s=end if np.isfinite(end) else None)
    return pp,dict(status='rest_unconfirmed',next_strike_guard_s=end if np.isfinite(end) else None)


def target_pot_line(shot,quad):
    if not shot.get('target_id'):return dict(status='unresolved',reason='target_identity_unresolved',points=[])
    anchor=np.array(shot['target_initial_pixel']);track=shot.get('target_track',[])
    cuts=[t for t in shot.get('camera_interruptions',[]) if t>=shot.get('strike_time_s',float('-inf'))]
    if cuts:track=[p for p in track if p['time_s']<min(cuts)]
    moving=[p for p in track if np.linalg.norm(np.array(p['pixel'])-anchor)>8]
    if len(moving)<3:return dict(status='unresolved',reason='insufficient_observed_target_motion',points=[])
    xy=np.array([anchor]+[p['pixel'] for p in moving]);delta=xy[-1]-anchor
    if np.linalg.norm(delta)<40:return dict(status='unresolved',reason='motion_too_short',points=[])
    _,_,vt=np.linalg.svd(xy-anchor,full_matrices=False);direction=vt[0]
    if direction@delta<0:direction=-direction
    perp=np.linalg.norm((xy-anchor)-((xy-anchor)@direction)[:,None]*direction,axis=1)
    if np.quantile(perp,.9)>7:return dict(status='unresolved',reason='target_path_not_straight',points=[])
    viable=[]
    for pocket in pockets(quad):
        d=np.array(pocket['pixel'])-anchor;perp_dist=abs(np.cross(direction,d))
        remaining=np.linalg.norm(np.array(pocket['pixel'])-xy[-1])
        if direction@d>0 and perp_dist<30 and remaining<100:viable.append((remaining+perp_dist,pocket,remaining))
    if len(viable)!=1:return dict(status='unresolved',reason='no_unique_near_observed_pocket',points=[])
    _,pocket,remaining=viable[0]
    return dict(status='geometry_supported_pot_candidate',target_id=shot['target_id'],pocket_id=pocket['id'],
        points=[dict(name='q1',pixel=anchor.tolist(),status='source_target_initial_position'),
                dict(name='q2',pixel=pocket['pixel'],status='calibrated_pocket_geometry')],
        last_observed_target_time_s=moving[-1]['time_s'],last_observed_distance_to_pocket_px=remaining,
        source_support_times_s=[p['time_s'] for p in moving],fit_residual_p90_px=float(np.quantile(perp,.9)),
        note='Two-point pot-line candidate supported by observed motion and scoring; pocket endpoint is geometric, not an observed ball centre.')


def holdout_check(track,quad):
    errors=[];windows=[]
    for i in range(7,len(track)-10,11):
        sample=track[i-6:i+9]
        if any(b['time_s']-a['time_s']>.041 for a,b in zip(sample,sample[1:])):continue
        left,right=track[i-1],track[i+3]
        hidden=track[i:i+3];support=track[i-6:i]+track[i+3:i+9]
        result=bridge(left,right,support,quad,target_verified=True)
        if result['status']!='inferred_candidate' or len(result['points'])!=3:continue
        e=np.linalg.norm(np.array([p['pixel'] for p in result['points']])-[p['pixel'] for p in hidden],axis=1)
        errors+=e.tolist();windows.append([left['time_s'],right['time_s']])
    return dict(withheld_points=len(errors),windows=windows,median_px=float(np.median(errors)) if errors else None,
                p95_px=float(np.quantile(errors,.95)) if errors else None,
                interpretation='Self-consistency on withheld detector centres; not independent occlusion ground truth.')
