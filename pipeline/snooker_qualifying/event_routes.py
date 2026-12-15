"""Semantic events over immutable cached observations; no model inference.

P1 is a pre-stroke stationary anchor, P2 is reserved for the first contact.
Sampling/gap boundaries never receive event IDs. Geometry is a candidate label,
not an independently verified contact, and never receives a training mask.
"""
import copy
import numpy as np
from routes import rdp


def distance(a,b):
    return float(np.linalg.norm(np.asarray(a)-b))


def observation(row,ball):
    p={k:row[k] for k in ['time_s','frame_index','pts','time_base','source_time_origin_s',
                          'source_field','field_time_estimated'] if k in row}
    p.update({k:copy.deepcopy(ball[k]) for k in ['pixel','confidence','radius_px','proposal_method',
                                               'ellipse_axes','source_measurement'] if k in ball})
    p.update(observed=True,interpolated=False,measurement_method=ball.get('proposal_method','detector'))
    return p


def annotate_observations(track,rows):
    lookup={round(r['time_s'],6):r for r in rows};result=[]
    for original in track:
        p=copy.deepcopy(original);row=lookup.get(round(p['time_s'],6))
        p['measurement_method']='cached_measurement_unresolved'
        if row:
            candidates=[b for b in row['balls'] if b['colour']=='cue_ball' and distance(b['pixel'],p['pixel'])<1.5]
            if candidates:
                b=min(candidates,key=lambda x:distance(x['pixel'],p['pixel']))
                p.update({k:copy.deepcopy(b[k]) for k in ['proposal_method','ellipse_axes'] if k in b})
                p['measurement_method']=b.get('proposal_method','detector')
            if row.get('view_eligible') is False:p['view_eligible']=False
        result.append(p)
    return result


def stationary_anchor(track,shot,rows):
    prior=shot['strike_time_s'];guess=np.array(track[0]['pixel'])
    candidates=[]
    for r in rows:
        if not prior-1.6<=r['time_s']<=min(prior+.04,track[0]['time_s']+.001) or r.get('view_eligible') is False:continue
        bb=[b for b in r['balls'] if b['colour']=='cue_ball' and b['confidence']>=.6 and
            not b.get('proposal_method') and distance(b['pixel'],guess)<60]
        if len(bb)==1:candidates.append(observation(r,bb[0]))
    if not candidates:candidates=[p for p in track if p['time_s']<=prior and p.get('confidence',0)>=.6]
    stable=[]
    for i,p in enumerate(candidates):
        window=[q for q in candidates[max(0,i-9):i+1] if p['time_s']-q['time_s']<=.4]
        if len(window)<4 or window[-1]['time_s']-window[0]['time_s']<.119:continue
        if any(b['time_s']-a['time_s']>.081 for a,b in zip(window,window[1:])):continue
        xy=np.array([q['pixel'] for q in window]);med=np.median(xy,axis=0)
        if np.max(np.linalg.norm(xy-med,axis=1))<2.5:stable=window
    if not stable:
        # Repeated weak detections can establish an anchor without pretending
        # their per-frame confidence improved. Require a longer, unique sequence
        # at the actual departure origin; source ellipse proposals do not qualify.
        weak=[]
        for row in rows:
            if not prior-1.6 <= row['time_s'] < min(prior,track[0]['time_s']) or row.get('view_eligible') is False:
                weak=[];continue
            balls=[b for b in row['balls'] if b['colour']=='cue_ball' and
                   b.get('confidence',0)>=.35 and not b.get('proposal_method')]
            if len(balls)!=1 or distance(balls[0]['pixel'],guess)>6:
                weak=[];continue
            p=observation(row,balls[0])
            if weak and (p['time_s']-weak[-1]['time_s']>.081 or distance(p['pixel'],weak[0]['pixel'])>2.5):weak=[]
            weak.append(p)
            if len(weak)>=10 and weak[-1]['time_s']-weak[0]['time_s']>=.399:
                stable=weak[-16:]
        if stable:
            med=np.median([p['pixel'] for p in stable],axis=0)
            p=min(stable,key=lambda p:distance(p['pixel'],med))
            return dict(p,name='p1',kind='stationary_start',status='repeated_weak_detector_static_support',
                        training_mask=False,support_times_s=[q['time_s'] for q in stable]),stable
    if not stable:
        return dict(name='p1',kind='stationary_start',pixel=None,time_s=None,status='unresolved',
                    observed=False,training_mask=False,reason='no_repeated_pre_stroke_static_evidence'),[]
    # An interior witness avoids calling the first blurred departure frame static.
    support=stable[:-2] if len(stable)>=6 else stable
    med=np.median([p['pixel'] for p in support],axis=0)
    p=min(support,key=lambda p:distance(p['pixel'],med))
    node=dict(p,name='p1',kind='stationary_start',status='observed_static_support',training_mask=False,
              support_times_s=[q['time_s'] for q in stable])
    return node,stable


def rail_distance(pixel,quad):
    distances=[]
    for i,(a,b) in enumerate(zip(quad,quad[1:]+quad[:1])):
        a=np.array(a);v=np.array(b)-a;u=np.clip((np.array(pixel)-a)@v/max(v@v,1e-9),0,1)
        distances.append((distance(pixel,a+u*v),i))
    return min(distances)


def rail_candidate(pixel,incoming,outgoing,quad,band):
    options=[]
    for i,(a,b) in enumerate(zip(quad,quad[1:]+quad[:1])):
        a=np.asarray(a);v=np.asarray(b)-a;normal=np.array([-v[1],v[0]])/np.linalg.norm(v)
        gap=abs((np.asarray(pixel)-a)@normal)
        if gap>band or (incoming@normal)*(outgoing@normal)>=0:continue
        reflected=incoming-2*(incoming@normal)*normal
        mismatch=angle(reflected,outgoing)
        if mismatch<55:options.append((mismatch,i,float(gap)))
    return min(options) if options else None


def specific_rail_distance(pixel,quad,index):
    a=np.array(quad[index]);v=np.array(quad[(index+1)%len(quad)])-a
    normal=np.array([-v[1],v[0]])/np.linalg.norm(v)
    return float(abs((np.asarray(pixel)-a)@normal))


def near_object(pixel,shot,radius):
    return any(b['colour']!='cue_ball' and b.get('confidence',1)>.5 and
               distance(pixel,b['pixel'])<radius+b.get('radius_px',radius)+9
               for b in shot.get('ball_inventory',[]))


def quality_filter(track,shot,quad):
    accepted=[];suspect=[]
    reliable_radii=[p.get('radius_px',12) for p in track if p.get('confidence',0)>=.65]
    nominal=float(np.median(reliable_radii)) if reliable_radii else 12.
    for i,p in enumerate(track):
        why=None;rad=max(p.get('radius_px',12),nominal);low=p.get('confidence',1)<.55 or 'ellipse' in p.get('measurement_method','')
        if p.get('view_eligible') is False:why='non_main_view'
        if 0<i<len(track)-1 and not why:
            a,b=track[i-1],track[i+1];dt=b['time_s']-a['time_s']
            u=(p['time_s']-a['time_s'])/max(dt,1e-9)
            prediction=np.array(a['pixel'])*(1-u)+np.array(b['pixel'])*u
            residual=distance(p['pixel'],prediction)
            segment=np.array(b['pixel'])-a['pixel'];norm=segment@segment
            projection=np.array(a['pixel'])+np.clip((np.array(p['pixel'])-a['pixel'])@segment/max(norm,1e-9),0,1)*segment
            perpendicular=distance(p['pixel'],projection)
            protected=near_object(p['pixel'],shot,rad*2) or rail_distance(p['pixel'],quad)[0]<rad*2.8
            if dt<=.161 and residual>max(12,rad) and not protected:
                incoming=np.array(p['pixel'])-a['pixel'];outgoing=np.array(b['pixel'])-p['pixel']
                lengths=np.linalg.norm(incoming),np.linalg.norm(outgoing)
                if min(lengths)>max(10,rad*.8) and incoming@outgoing<-.35*lengths[0]*lengths[1]:
                    why='isolated_jump_with_return_no_collision_support'
            if low and not protected and dt<=.161 and perpendicular>max(8,rad*.7):
                why=why or 'weak_centre_disagrees_with_temporal_shoulders'
        if low and not why:
            after=[q for q in track[i+1:i+9] if q['time_s']-p['time_s']<=.36 and q.get('confidence',0)>=.65]
            if len(after)>=4:
                xy=np.array([q['pixel'] for q in after]);med=np.median(xy,axis=0)
                if np.max(np.linalg.norm(xy-med,axis=1))<2.5 and distance(p['pixel'],med)>max(4,rad*.35):
                    why='partial_reappearance_centre_disagrees_with_stable_full_ball'
        if why:suspect.append(dict(p,reason=why,used_for_events=False,training_mask=False))
        else:accepted.append(p)
    return accepted,suspect


def contact_event(track,shot):
    unknown=dict(name='p2',kind='first_contact',pixel=None,time_s=None,status='unresolved',
                 observed=False,training_mask=False,target_id=shot.get('target_id'))
    if not shot.get('target_id') or not shot.get('target_initial_pixel'):return unknown
    target=np.array(shot['target_initial_pixel'])
    balls=[b for b in shot.get('ball_inventory',[]) if b['colour']==shot.get('target_colour')]
    obj=min(balls,key=lambda b:distance(b['pixel'],target)) if balls else {}
    objrad=obj.get('radius_px',12)
    early=[p for p in track if shot['strike_time_s']-.5<=p['time_s']<=shot.get('contact_search_end_s',shot['strike_time_s']+4)]
    onset=(shot.get('contact') or {}).get('target_motion_time_s')
    # Earliest entry into the two-radius contact envelope, never a later minimum
    # distance to a position the object has already vacated.
    for a,b in zip(early,early[1:]):
        dt=b['time_s']-a['time_s']
        if dt>.241 or (onset is not None and a['time_s']>onset+.04):continue
        full=[p.get('radius_px',12) for p in early if abs(p['time_s']-b['time_s'])<=.28 and
              p.get('confidence',0)>=.6 and 'ellipse' not in p.get('measurement_method','')]
        # A motion-blurred ellipse's minor axis is not the physical ball radius.
        cue_radius=float(np.median(full)) if full else objrad
        nominal_radius=objrad+cue_radius
        radius_tolerance=max(3.,nominal_radius*.08)
        radius=nominal_radius+radius_tolerance
        aa=np.array(a['pixel']);v=np.array(b['pixel'])-aa;rel=aa-target
        if np.linalg.norm(v)<3 or np.linalg.norm(rel)<radius-2:continue
        A=v@v;B=2*rel@v;C=rel@rel-radius*radius;disc=B*B-4*A*C
        if disc<0:continue
        u=(-B-np.sqrt(disc))/(2*A)
        if not -.03<=u<=1.03:continue
        u=float(np.clip(u,0,1));xy=aa+u*v;t=a['time_s']+u*dt
        post=[p for p in early if t<p['time_s']<=t+.24]
        if not post:continue
        # A grazing pass lacking both a motion witness and a cue-direction/speed
        # response stays unresolved rather than fabricating an impact.
        vin=v/dt
        if len(post)>=2:
            vout=(np.array(post[-1]['pixel'])-post[0]['pixel'])/max(post[-1]['time_s']-post[0]['time_s'],.04)
            response=distance(vout,vin)>max(30,np.linalg.norm(vin)*.22)
        else:response=False
        motion=onset is not None and t-.08<=onset<=t+.6
        if not response and not motion:continue
        surface=xy+(target-xy)*cue_radius/max(radius,1)
        return dict(name='p2',kind='first_contact',pixel=xy.tolist(),time_s=float(t),
                    time_window_s=[a['time_s'],b['time_s']],status='geometry_candidate',observed=False,
                    training_mask=False,target_id=shot['target_id'],target_colour=shot.get('target_colour'),
                    contact_surface_pixel=surface.tolist(),support_times_s=[a['time_s'],b['time_s']],
                    target_motion_onset_s=onset,centre_distance_px=float(radius),nominal_radius_sum_px=float(nominal_radius),
                    radius_tolerance_px=float(radius_tolerance),
                    uncertainty_px=max(4.,radius*.18),method='earliest_contact_envelope_entry_with_motion_response')
    return unknown


def rest_event(track,after):
    reliable=[p for p in track if p.get('confidence',1)>=.6 and p.get('view_eligible') is not False]
    for i,p in enumerate(reliable):
        if p['time_s']<after+.4:continue
        # A later dropout ends this evidence segment; it must not invalidate
        # static support already collected, nor join separate short fragments.
        w=[]
        for q in reliable[i:]:
            if q['time_s']>p['time_s']+.640001:break
            if w and q['time_s']-w[-1]['time_s']>.081:break
            w.append(q)
        if len(w)<8 or w[-1]['time_s']-w[0]['time_s']<.279999:continue
        xy=np.array([q['pixel'] for q in w]);med=np.median(xy,axis=0)
        if np.max(np.linalg.norm(xy-med,axis=1))>2.8:continue
        # Short segments need a drift check: a slowly rolling ball can fit
        # the spatial radius without having settled.
        if w[-1]['time_s']-w[0]['time_s']<.55 and distance(np.median(xy[:3],axis=0),np.median(xy[-3:],axis=0))>2:continue
        representative=min(w,key=lambda q:distance(q['pixel'],med))
        return dict(kind='rest',pixel=representative['pixel'],time_s=representative['time_s'],
                    status='observed_static_support',observed=True,training_mask=False,
                    support_times_s=[q['time_s'] for q in w],rest_onset_s=p['time_s'])
    return dict(kind='rest',pixel=None,time_s=None,status='unresolved',observed=False,training_mask=False,
                reason='no_sustained_rest_evidence')


def angle(a,b):
    return float(np.degrees(np.arccos(np.clip(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-9),-1,1))))


def fit_turn(track,i):
    p=track[i];xy=np.array(p['pixel']);rad=p.get('radius_px',12)
    before=[q for q in track[:i] if .04<=p['time_s']-q['time_s']<=.7 and 15<distance(q['pixel'],xy)<110][-12:]
    after=[q for q in track[i+1:] if .04<=q['time_s']-p['time_s']<=.7 and 15<distance(q['pixel'],xy)<110][:12]
    if len(before)<3 or len(after)<3:return xy,[],max(4,rad*.4)
    lines=[];res=[]
    for group in [before,after]:
        points=np.array([q['pixel'] for q in group]);centre=np.mean(points,axis=0)
        _,_,vt=np.linalg.svd(points-centre,full_matrices=False);direction=vt[0]
        res.extend(np.linalg.norm(points-centre-((points-centre)@direction)[:,None]*direction,axis=1))
        lines.append((centre,direction))
    (a,u),(b,v)=lines;matrix=np.c_[u,-v]
    if abs(np.linalg.det(matrix))<.25:return xy,[],max(4,rad*.4)
    params=np.linalg.solve(matrix,b-a);intersection=a+params[0]*u
    if distance(intersection,xy)>max(30,rad*2.5) or np.quantile(res,.9)>6:return xy,[],max(4,rad*.4)
    return intersection,[q['time_s'] for q in before+after],max(3,float(np.quantile(res,.9)))


def subsequent_events(track,contact,rest,shot,quad,gaps):
    start=contact.get('time_s')
    independent_contact=start is None
    anchor=contact
    if independent_contact:
        # A missing first contact does not invalidate later local bank evidence.
        # This anchor only bounds the search; it is never exported as P2.
        before=[p for p in track if p['time_s']<=shot['strike_time_s']]
        anchor=before[-1] if before else track[0]
        start=anchor['time_s']
    end=rest.get('time_s') or track[-1]['time_s']
    pp=[dict(time_s=start,pixel=anchor['pixel'],confidence=1.,radius_px=anchor.get('radius_px',12))]+[
        p for p in track if start<p['time_s']<=end and
        (p.get('confidence',1)>=.55 or p.get('validated_source_track') is True)]
    if len(pp)<5:return [],[]
    xy=np.array([p['pixel'] for p in pp]);smooth=xy.copy()
    for i in range(1,len(pp)-1):smooth[i]=np.median(xy[i-1:i+2],axis=0)
    rad=float(np.median([p.get('radius_px',12) for p in pp]));inds=rdp(smooth,max(9,rad*.8))
    candidates=[];ambiguous=[]
    for left,i,right in zip(inds,inds[1:],inds[2:]):
        # These cached quads follow the outer cushion reference, not its nose.
        # Retain the measured distance in the candidate instead of snapping it.
        rail_band=rad*4.5
        rail_match=rail_candidate(pp[i]['pixel'],smooth[i]-smooth[left],smooth[right]-smooth[i],quad,rail_band)
        at_rail=rail_match is not None
        if at_rail:
            # RDP picks the largest chord error, which can be later than the
            # rebound. Local closest approach to the same rail is its witness.
            rail_id=rail_match[1]
            local=[j for j in range(left+1,right) if abs(pp[j]['time_s']-pp[i]['time_s'])<=.32]
            if local:i=min(local,key=lambda j:specific_rail_distance(pp[j]['pixel'],quad,rail_id))
        p=pp[i];vin=smooth[i]-smooth[left];vout=smooth[right]-smooth[i];turn=angle(vin,vout)
        close_cushion=at_rail and turn>=40 and p['time_s']-start>=.08
        min_travel=max(9,rad*.6) if close_cushion else max(22,rad*1.7)
        if min(np.linalg.norm(vin),np.linalg.norm(vout))<min_travel or turn<(15 if at_rail else 30):continue
        if not close_cushion and (p['time_s']-start<.24 or distance(p['pixel'],anchor['pixel'])<rad*2.3):continue
        if rest.get('pixel') is not None and distance(p['pixel'],rest['pixel'])<rad*1.7:continue
        nearby_gap=any(g['window'][0]<=p['time_s']<=g['window'][1] for g in gaps)
        if nearby_gap:
            ambiguous.append(dict(time_s=p['time_s'],pixel=p['pixel'],reason='turn_at_unresolved_observation_boundary'))
            continue
        pos,support,uncertainty=fit_turn(pp,i)
        if at_rail:rail=specific_rail_distance(pos,quad,rail_id)
        else:rail,rail_id=rail_distance(pos,quad)
        kind='cushion' if at_rail and rail<rail_band else 'significant_turn'
        if independent_contact:
            # Unknown-target turns could be the unresolved first collision.
            # Keep only independently supported banks, never rename a turn P2.
            if kind!='cushion':continue
            if not support or not any(t<p['time_s'] for t in support) or not any(t>p['time_s'] for t in support):continue
            if any('camera_interruption' in g['reasons'] and g['window'][0]<max(support) and
                   g['window'][1]>min(support) for g in gaps):
                ambiguous.append(dict(time_s=p['time_s'],pixel=p['pixel'],reason='bank_support_crosses_camera_interruption'))
                continue
        candidate=dict(kind=kind,pixel=pos.tolist(),time_s=p['time_s'],time_window_s=[pp[max(0,i-1)]['time_s'],pp[min(len(pp)-1,i+1)]['time_s']],
                       angle_degrees=turn,status='geometry_candidate' if kind=='cushion' else 'needs_review',
                       observed=False,training_mask=False,support_times_s=support or [pp[left]['time_s'],p['time_s'],pp[right]['time_s']],
                       uncertainty_px=uncertainty,method='multi_frame_direction_change',rail_id=rail_id if kind=='cushion' else None,
                       outer_rail_distance_px=float(rail),outer_rail_band_px=float(rail_band))
        if independent_contact:candidate['first_contact_dependency']='independent_local_cushion_evidence'
        if kind=='significant_turn':candidate['reason']='ball_contact_or_spin_not_yet_disambiguated'
        if candidates and (p['time_s']-candidates[-1]['time_s']<.28 or distance(pos,candidates[-1]['pixel'])<rad*2.5):
            if turn>candidates[-1]['angle_degrees']:candidates[-1]=candidate
        else:candidates.append(candidate)
    return candidates,ambiguous


def event_route(track,shot,quad,rows=()):
    if not track:return dict(points=[],edges=[],gaps=[],source_observations=[],accepted_observations=[],
                             suspect_observations=[],blockers=['no_cue_observations'],complete_candidate=False)
    raw=annotate_observations(track,rows);p1,static=stationary_anchor(raw,shot,rows)
    context={p['time_s']:p for p in static if p['time_s']<raw[0]['time_s']}
    context.update({p['time_s']:p for p in raw});raw=[context[t] for t in sorted(context)]
    accepted,suspect=quality_filter(raw,shot,quad)
    if len(accepted)<2:accepted=raw[:1]
    gaps=[]
    cuts=shot.get('camera_interruptions',[])+[r['time_s'] for r in rows if r.get('view_eligible') is False]
    for a,b in zip(accepted,accepted[1:]):
        camera=any(a['time_s']<t<=b['time_s'] for t in cuts)
        if b['time_s']-a['time_s']>.081 or camera:
            gaps.append(dict(window=[a['time_s'],b['time_s']],status='unresolved',
                             reasons=['camera_interruption' if camera else 'missing_or_rejected_measurements']))
    contact=contact_event(accepted,shot)
    if contact['time_s'] is not None and any(g['window'][0]<=contact['time_s']<=g['window'][1] and
            ('camera_interruption' in g['reasons'] or g['window'][1]-g['window'][0]>.24) for g in gaps):
        contact.update(pixel=None,time_s=None,status='unresolved',reason='contact_inside_unsupported_gap')
    rest=rest_event(accepted,contact['time_s'] or shot['strike_time_s'])
    # A player's later occlusion after the ball stopped is not part of this shot.
    active_start=p1['time_s'] if p1['time_s'] is not None else accepted[0]['time_s']
    active_end=rest['time_s'] if rest['time_s'] is not None else accepted[-1]['time_s']
    outside_gaps=[g for g in gaps if g['window'][0]>=active_end or g['window'][1]<=active_start]
    gaps=[g for g in gaps if g not in outside_gaps]
    later,ambiguous=subsequent_events(accepted,contact,rest,shot,quad,gaps)
    nodes=[p1,contact]+later+[rest]
    for i,p in enumerate(nodes):
        p['name']=f'p{i+1}'
        if p['pixel'] is not None:
            p['x'],p['y']=p['pixel'];p['x_normalized']=p['x']/1920;p['y_normalized']=p['y']/1080
    edges=[]
    for a,b in zip(nodes,nodes[1:]):
        blocked=a['pixel'] is None or b['pixel'] is None
        if not blocked:blocked=any(g['window'][0]<b['time_s'] and g['window'][1]>a['time_s'] for g in gaps)
        edge=dict(start=a['name'],end=b['name'],status='unresolved' if blocked else 'event_geometry',
                  observed=False,training_mask=False)
        if a['name']=='p1' and b['name']=='p2' and a['pixel'] is not None and b['pixel'] is not None:
            edge['missing_measurement_display']='dashed_geometric_inference'
        edges.append(edge)
    blockers=[]
    for node,reason in [(p1,'stationary_start_unresolved'),(contact,'first_contact_unresolved'),(rest,'rest_unresolved')]:
        if node['pixel'] is None:blockers.append(reason)
    if gaps:blockers.append('unresolved_observation_intervals')
    if ambiguous:blockers.append('turns_near_observation_boundaries')
    if any(p['kind']=='significant_turn' for p in nodes):blockers.append('unclassified_significant_turn')
    return dict(schema='snooker.semantic_events/v2',points=nodes,edges=edges,gaps=gaps,
                source_observations=raw,accepted_observations=accepted,suspect_observations=suspect,
                ambiguous_turns=ambiguous,outside_stroke_gaps=outside_gaps,blockers=blockers,complete_candidate=not blockers,
                note='Event geometry candidates; source measurements and gap boundaries are separate. No independently validated training truth.')
