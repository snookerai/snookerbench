"""Recover first contact from local source measurements and target motion.

Identity is an output of competing hypotheses, never a prerequisite. A pocket
ray alone cannot create a contact. P2 stores the cue CENTRE; surface is separate.
All inferred points retain uncertainty and remain excluded from training truth.
"""
import copy
import numpy as np
from event_routes import contact_event, distance


def motion_fit(points,anchor):
    if len(points)<2:return None
    tt=np.array([p['time_s'] for p in points]);xy=np.array([p['pixel'] for p in points])
    if tt[-1]-tt[0]<.039:return None
    design=np.c_[np.ones(len(tt)),tt-tt[0]];coef=np.linalg.lstsq(design,xy,rcond=None)[0]
    velocity=coef[1];speed=float(np.linalg.norm(velocity))
    if speed<25:return None
    t=float(tt[0]-(coef[0]-anchor)@velocity/(speed*speed))
    origin=coef[0]+velocity*(t-tt[0])
    return dict(time_s=t,direction=(velocity/speed).tolist(),speed_px_s=speed,
                origin_error_px=distance(origin,anchor),residual_px=float(np.max(np.linalg.norm(design@coef-xy,axis=1))))


def locate_from_motion(cue,anchor,radius_sum,motion,coarse_time):
    fit=motion_fit(motion,anchor)
    if not fit or fit['origin_error_px']>max(7,radius_sum*.26) or fit['residual_px']>6:return None
    if abs(fit['time_s']-coarse_time)>.16:return None
    anchor=np.array(anchor);direction=np.array(fit['direction']);R=radius_sum
    # Use the incoming flight only, avoiding the collision-blurred frame and
    # the post-contact deflection. Static pre-strike points do not fit velocity.
    def incoming_until(end):
        points=[p for p in cue if fit['time_s']-.32<=p['time_s']<=end and R*1.01<distance(p['pixel'],anchor)<R+280]
        return [p for i,p in enumerate(points) if i==len(points)-1 or distance(p['pixel'],points[i+1]['pixel'])>3][-3:]
    incoming=incoming_until(fit['time_s']+.005)
    if len(incoming)<2:incoming=incoming_until(fit['time_s']+.04)
    if len(incoming)<2:return None
    tt=np.array([p['time_s'] for p in incoming]);xy=np.array([p['pixel'] for p in incoming]);base=tt[-1]
    coef=np.linalg.lstsq(np.c_[np.ones(len(tt)),tt-base],xy,rcond=None)[0];v=coef[1];speed=np.linalg.norm(v)
    if speed<35:return None
    incoming_error=float(np.max(np.linalg.norm(np.c_[np.ones(len(tt)),tt-base]@coef-xy,axis=1)))
    if incoming_error>8:return None
    u=v/speed;normal=np.array([-u[1],u[0]])
    # Modest radius uncertainty accommodates projection/detection extents.
    # Nearly head-on rays keep the radius prior; an unstable line intersection
    # must not send the ghost ball arbitrarily far away.
    denom=float(direction@normal)
    if abs(denom)>.18:
        r_fit=float((anchor-coef[0])@normal/denom)
        R=float(np.clip(r_fit,R*.82,R*1.18))
    ghost=anchor-direction*R
    mismatch=float(abs((ghost-coef[0])@normal))
    if mismatch>max(10,R*.42):return None
    t=float(base+(ghost-coef[0])@v/(speed*speed))
    if abs(t-fit['time_s'])>.09:return None
    # A fitted impact must be bracketed by actual local cue observations.
    before=[p for p in cue if p['time_s']<=t];after=[p for p in cue if p['time_s']>=t]
    if not before or not after:return None
    a,b=before[-1],after[0]
    if b['time_s']-a['time_s']>.121:return None
    incoming_point=coef[0]+v*(t-base)
    p=(ghost+incoming_point)/2
    return dict(name='p2',kind='first_contact',pixel=p.tolist(),time_s=t,
                time_window_s=[min(a['time_s'],fit['time_s']-.02),max(b['time_s'],fit['time_s']+.02)],
                status='source_motion_geometry',observed=False,training_mask=False,
                contact_surface_pixel=((p+anchor)/2).tolist(),target_initial_pixel=anchor.tolist(),
                support_times_s=sorted(set([q['time_s'] for q in incoming+motion]+[a['time_s'],b['time_s']])),
                target_motion_fit=fit,nominal_radius_sum_px=radius_sum,centre_distance_px=R,
                incoming_ray_residual_px=mismatch,incoming_fit_residual_px=incoming_error,
                uncertainty_px=max(4.,R*.2,mismatch,fit['origin_error_px']),
                method='source_cue_incoming_and_measured_object_outgoing_joint_geometry',
                cue_support=copy.deepcopy(incoming),target_support=copy.deepcopy(motion),
                cue_bracket=copy.deepcopy([a,b]))


def source_cue_track(track,source_rows,objects=()):
    """Source silhouettes are gated by cached cue temporal shoulders.

    A broad colour mask can also see pink highlights or the cue stick; it is
    only a proposal generator, never a stand-alone ball classifier.
    """
    result=[]
    if not track:return result
    for row in source_rows:
        t=row['time_s'];left=[p for p in track if p['time_s']<=t];right=[p for p in track if p['time_s']>=t]
        if not right:
            # A detector dropout is not the end of a source-visible flight.
            # Continue only a short, already established silhouette track;
            # never reacquire a distant highlight or bridge another cut.
            if len(result)<3 or t-result[-1]['time_s']>.081 or t-track[-1]['time_s']>.8:continue
            aa,bb=result[-2:];dt=bb['time_s']-aa['time_s']
            velocity=(np.array(bb['pixel'])-aa['pixel'])/max(dt,.001)
            prediction=np.array(bb['pixel'])+velocity*(t-bb['time_s'])
            radius=float(np.median([p.get('radius_px',12) for p in result[-3:]]))
            contact_nearby=any(o.get('colour')!='cue_ball' and distance(bb['pixel'],o['pixel'])<radius*3+o.get('radius_px',radius) for o in objects)
            choices=sorted((min(distance(b['pixel'],prediction),distance(b['pixel'],bb['pixel'])) if contact_nearby else distance(b['pixel'],prediction),j) for j,b in enumerate(row['balls'])
                if b['colour']=='cue_ball' and .55*radius<=b.get('radius_px',radius)<=1.8*radius)
            limit=min(35.,max(12.,np.linalg.norm(velocity)*(t-bb['time_s'])*.4+10))
            if not choices or choices[0][0]>limit:continue
            if len(choices)>1 and choices[1][0]-choices[0][0]<6:continue
            ball=copy.deepcopy(row['balls'][choices[0][1]])
            result.append(dict(ball,**{k:row[k] for k in ['time_s','pts','time_base','source_time_origin_s','source_field','file','box'] if k in row},
                               observed=True,association_method='short_continuous_source_tail_after_detector_dropout'))
            continue
        a,b=(left[-1] if left else track[0]),right[0];dt=b['time_s']-a['time_s']
        if dt>.401:continue
        pred=np.array(a['pixel'])+(np.array(b['pixel'])-a['pixel'])*(t-a['time_s'])/max(dt,1e-6)
        alternative=pred
        if len(result)>=2 and t-result[-1]['time_s']<=.081:
            aa,bb=result[-2:];alternative=np.array(bb['pixel'])+(np.array(bb['pixel'])-aa['pixel'])*(t-bb['time_s'])/max(.04,bb['time_s']-aa['time_s'])
        candidates=sorted((min(distance(bb['pixel'],pred),distance(bb['pixel'],alternative)),i) for i,bb in enumerate(row['balls']) if bb['colour']=='cue_ball')
        if not candidates or candidates[0][0]>max(40,min(70,distance(a['pixel'],b['pixel'])*.4)):continue
        if len(candidates)>1 and candidates[1][0]-candidates[0][0]<6:continue
        ball=copy.deepcopy(row['balls'][candidates[0][1]])
        result.append(dict(ball,**{k:row[k] for k in ['time_s','pts','time_base','source_time_origin_s','source_field','file','box'] if k in row},observed=True))
    # Only fill absent times with cached measurements; preserve both collections
    # independently in the audit rather than overwrite the upstream cache.
    times={round(p['time_s'],5) for p in result}
    if source_rows:
        result += [copy.deepcopy(p) for p in track if source_rows[0]['time_s']<=p['time_s']<=source_rows[-1]['time_s'] and round(p['time_s'],5) not in times]
    else:result=copy.deepcopy(track)
    return sorted(result,key=lambda p:p['time_s'])


def local_motion_hypotheses(seed,rows,coarse,others):
    anchor=np.array(seed['pixel']);rad=seed.get('radius_px',12);result=[]
    for i,row in enumerate(rows):
        if not coarse-.04<=row['time_s']<=coarse+.16:continue
        for ball in row['balls']:
            if ball['colour']!=seed['colour']:continue
            d=distance(ball['pixel'],anchor)
            if not max(2.5,rad*.17)<d<150:continue
            if any(distance(ball['pixel'],o)<max(6,rad*.65) for o in others):continue
            points=[dict(time_s=row['time_s'],**copy.deepcopy(ball))]
            for nxt in rows[i+1:i+5]:
                dt=nxt['time_s']-points[-1]['time_s']
                if dt>.081:break
                if len(points)==1:
                    vel=(np.array(points[-1]['pixel'])-anchor)/max(.04,points[-1]['time_s']-coarse)
                else:vel=(np.array(points[-1]['pixel'])-points[-2]['pixel'])/(points[-1]['time_s']-points[-2]['time_s'])
                pred=np.array(points[-1]['pixel'])+vel*dt
                options=sorted((distance(b['pixel'],pred),j) for j,b in enumerate(nxt['balls']) if b['colour']==seed['colour'] and distance(b['pixel'],anchor)>d-3 and not any(distance(b['pixel'],o)<max(6,rad*.65) for o in others))
                if not options or options[0][0]>(80 if len(points)==1 else 25):break
                bb=nxt['balls'][options[0][1]]
                points.append(dict(time_s=nxt['time_s'],**copy.deepcopy(bb)))
                if len(points)>=3:break
            if len(points)>=2:result.append(points)
    return result


def cue_response_contact(cue, seed, coarse):
    """Local cue contact evidence does not require an outgoing object label.

    Keep this a geometric candidate: the bracketing source measurements and a
    sustained velocity response must agree at the initial object's envelope.
    """
    t=coarse['time_s'];R=coarse['nominal_radius_sum_px']
    before=[p for p in cue if p['time_s']<=t]
    after=[p for p in cue if t<p['time_s']<=t+.18]
    if not before or len(after)<3:return None
    a=before[-1];b=after[0];dt=b['time_s']-a['time_s']
    if not 0<dt<=.121 or any(q['time_s']-p['time_s']>.081 for p,q in zip(after,after[1:])):return None
    after=after[:4]
    vin=(np.asarray(b['pixel'])-a['pixel'])/dt
    speed=float(np.linalg.norm(vin))
    if speed<80:return None
    tt=np.array([p['time_s']-t for p in after]);xy=np.array([p['pixel'] for p in after])
    design=np.c_[np.ones(len(tt)),tt];coef=np.linalg.lstsq(design,xy,rcond=None)[0]
    residual=float(np.max(np.linalg.norm(design@coef-xy,axis=1)))
    mismatch=distance(coef[0],coarse['pixel'])
    if residual>3 or mismatch>max(10,R*.45):return None
    vout=coef[1];out_speed=np.linalg.norm(vout)
    turn=float(np.degrees(np.arccos(np.clip(vin@vout/max(speed*out_speed,1e-9),-1,1))))
    if not (turn>=25 or out_speed<speed*.6):return None
    # Response must be local to a visible initial ball, not a remote slowdown.
    if min(distance(p['pixel'],seed['pixel']) for p in after[:2])>R+8:return None
    p=copy.deepcopy(coarse)
    p.update(status='cue_response_geometry_candidate',method='cue_contact_envelope_and_sustained_response',
             cue_bracket=copy.deepcopy([a,b]),cue_support=copy.deepcopy([a]+after),
             target_support=[],target_initial_pixel=copy.deepcopy(seed['pixel']),
             support_times_s=[a['time_s']]+[q['time_s'] for q in after],
             response_turn_degrees=turn,response_speed_ratio=float(out_speed/speed),
             response_fit_residual_px=residual,response_contact_mismatch_px=mismatch,
             uncertainty_px=max(coarse['uncertainty_px'],mismatch),observed=False,training_mask=False)
    return p


def motion_led_contact(seed,cue,source_rows,others,strike,end):
    """Joint onset/flight fit when native sampling misses the contact envelope.

    A stationary object must start moving at the intersection with the incoming
    cue flight. Never use a pocket direction or a scoring colour as evidence.
    """
    if not source_rows:return []
    R=2*seed.get('radius_px',12)
    if any(distance(seed['pixel'],p)<R*1.5 for p in others):return []
    close=[p for p in cue if strike-.1<=p['time_s']<=end and distance(p['pixel'],seed['pixel'])<R+60]
    options=[];seen=set()
    for witness in close:
        for motion in local_motion_hypotheses(seed,source_rows,witness['time_s'],others):
            key=tuple(p['time_s'] for p in motion)
            if key in seen or len(motion)<3:continue
            seen.add(key);fit=motion_fit(motion,seed['pixel'])
            if not fit or not strike-.1<=fit['time_s']<end:continue
            static=[r['time_s'] for r in source_rows if fit['time_s']-.4<=r['time_s']<=fit['time_s']-.04
                    and len([b for b in r['balls'] if b['colour']==seed['colour'] and distance(b['pixel'],seed['pixel'])<4])==1]
            if len(static)<3 or max(static)-min(static)<.079:continue
            p=locate_from_motion(cue,seed['pixel'],R,motion,fit['time_s'])
            if p is None or len(p['cue_support'])<3:continue
            if any(b['time_s']-a['time_s']>.081 for a,b in zip(p['cue_support'],p['cue_support'][1:])):continue
            p.update(method='motion_led_joint_contact_without_sampled_envelope',
                     static_target_support_times_s=static,
                     motion_evidence_method='motion_led_source_object_onset')
            score=p['incoming_ray_residual_px']+fit['origin_error_px']*2+fit['residual_px']
            options.append((score,p))
    return options


def recover_contact(shot,track,rows,source_rows,pocket_candidates):
    cut_times=[r['time_s'] for r in rows if r.get('view_eligible') is False and r['time_s']>=shot['strike_time_s']-.1]
    cut_times+=shot.get('camera_interruptions',[])
    cut=min(cut_times) if cut_times else float('inf')
    source_rows=[r for r in source_rows if r['time_s']<cut]
    rows=[r for r in rows if r['time_s']<cut]
    cue=[p for p in source_cue_track(track,source_rows,objects=shot['ball_inventory']) if p['time_s']<cut]
    cue_seeds=[b for b in shot['ball_inventory'] if b['colour']=='cue_ball']
    cue_origin=np.array(cue_seeds[0]['pixel']) if cue_seeds else None
    inventory=shot['ball_inventory'];candidates=[];rejected=[]
    for index,original in enumerate(inventory):
        if original['colour']=='cue_ball' or original.get('confidence',0)<.5 or original.get('proposal_method'):continue
        if cue_origin is not None and distance(original['pixel'],cue_origin)<original.get('radius_px',12):continue
        seed=copy.deepcopy(original);anchor=seed['pixel'];static=[]
        # Coloured-ball source masks can refine a unique visible seed. Red packs
        # use detector seeds because merged colour contours bias their centres.
        if seed['colour'] not in ['red','black']:
            for row in source_rows:
                if row['time_s']>shot['strike_time_s']-.04:continue
                near=[b for b in row['balls'] if b['colour']==seed['colour'] and distance(b['pixel'],anchor)<8]
                if len(near)==1:static.append(near[0])
            if len(static)>=2:
                centre=np.median([p['pixel'] for p in static],axis=0).tolist()
                if distance(centre,anchor)<=4:seed['pixel']=centre
        temporary=dict(shot,target_id=f'local-seed-{index}',target_initial_pixel=seed['pixel'],target_colour=seed['colour'])
        coarse=contact_event(cue,temporary)
        if coarse['pixel'] is None:
            others=[b['pixel'] for j,b in enumerate(inventory) if j!=index and b['colour']==seed['colour'] and distance(b['pixel'],seed['pixel'])>10]
            options=motion_led_contact(seed,cue,source_rows,others,shot['strike_time_s'],shot.get('contact_search_end_s',shot['strike_time_s']+4))
            if options:
                score,p=min(options,key=lambda x:x[0])
                p.update(target_seed_index=index,target_colour=seed['colour'],identity_status='motion_supported_local_seed',pocket=None)
                candidates.append(dict(seed=index,target=seed,score=score,contact=p))
                continue
            rejected.append(dict(seed=index,reason='no_cue_approach_and_response'));continue
        ct=coarse['time_s'];R=coarse['nominal_radius_sum_px']
        others=[b['pixel'] for j,b in enumerate(inventory) if j!=index and b['colour']==seed['colour'] and distance(b['pixel'],seed['pixel'])>10]
        hypotheses=[]
        for pc in pocket_candidates:
            if pc['seed']==index:
                hypotheses.append((pc['hypothesis']['points'][:3],'cached_measured_pocket_track',pc['hypothesis']['pocket']))
        for motion in ([] if seed['colour'] in ['red','black'] and any(distance(seed['pixel'],o)<seed.get('radius_px',12)*3 for o in others) else local_motion_hypotheses(seed,source_rows or rows,ct,others)):
            hypotheses.append((motion,'local_source_object_motion',None))
        options=[]
        for motion,method,pocket in hypotheses:
            radius=R;radius_source='cached_ball_extents'
            mf=motion_fit(motion,seed['pixel'])
            static_cue=[b for row in source_rows if row['time_s']<=shot['strike_time_s']-.04 for b in row['balls'] if b['colour']=='cue_ball' and cue_origin is not None and distance(b['pixel'],cue_origin)<5 and b.get('axes') and min(b['axes'])>10 and max(b['axes'])/min(b['axes'])<2.5]
            if mf and len(static_cue)>=2 and cue_seeds:
                direction=np.array(mf['direction']);radii=[]
                for b in static_cue:
                    theta=np.deg2rad(b.get('ellipse_angle',0));axis=np.array([np.cos(theta),np.sin(theta)]);perp=np.array([-axis[1],axis[0]])
                    a,big=np.array(b['axes'])/2
                    radii.append(1/np.sqrt((direction@axis/a)**2+(direction@perp/big)**2))
                radius=float(2*np.median(radii)*seed.get('radius_px',12)/cue_seeds[0].get('radius_px',12))
                radius_source='static_source_silhouette_directional_radius_scaled_to_contact_depth'
            p=locate_from_motion(cue,seed['pixel'],radius,motion,ct)
            if p is None:continue
            p.update(radius_source=radius_source,target_seed_index=index,target_colour=seed['colour'],identity_status='motion_supported_local_seed',motion_evidence_method=method,pocket=pocket)
            score=p['incoming_ray_residual_px']+p['target_motion_fit']['origin_error_px']*2+p['target_motion_fit']['residual_px']
            options.append((score,p))
        if options:
            score,p=min(options,key=lambda z:z[0]);candidates.append(dict(seed=index,target=seed,score=score,contact=p))
        else:
            p=cue_response_contact(cue,seed,coarse)
            if p:
                p.update(target_seed_index=index,target_colour=seed['colour'],
                         identity_status='cue_response_supported_local_seed',
                         motion_evidence_method='cue_only_contact_response',pocket=None)
                candidates.append(dict(seed=index,target=seed,score=p['uncertainty_px']+5,contact=p))
            else:rejected.append(dict(seed=index,reason='object_motion_or_joint_geometry_not_supported',coarse_contact=coarse))
    strong=[c for c in candidates if c['contact'].get('motion_evidence_method')!='cue_only_contact_response']
    # Preserve the established joint-motion solution when available. Cue-only
    # recovery fills the missing-evidence case, not competing known solutions.
    selection=strong or candidates
    selection.sort(key=lambda c:(c['contact']['time_s'],c['score']))
    chosen=None
    if selection:
        earliest=selection[0]['contact']['time_s']
        contemporaneous=[c for c in selection if c['contact']['time_s']<=earliest+.10]
        contemporaneous.sort(key=lambda c:c['score'])
        if len(contemporaneous)==1 or contemporaneous[1]['score']-contemporaneous[0]['score']>=3:chosen=contemporaneous[0]
        if chosen and (not strong or chosen['contact'].get('motion_evidence_method')=='motion_led_source_object_onset') and any(r.get('coarse_contact',{}).get('time_s',float('inf'))<chosen['contact']['time_s']-.12 for r in rejected):
            chosen=None # Do not relabel a later K-ball collision as the first.
        if chosen and any(c['contact']['time_s']<chosen['contact']['time_s']-.12 for c in candidates):
            chosen=None # Joint-motion strength cannot make a later collision the first.
    return dict(contact=chosen['contact'] if chosen else None,target=chosen['target'] if chosen else None,
                candidates=candidates,rejected=rejected,supplementary_cue_observations=cue,
                camera_cut_s=cut if np.isfinite(cut) else None,
                status='motion_supported_contact' if chosen else 'unresolved_competing_or_insufficient_motion')
