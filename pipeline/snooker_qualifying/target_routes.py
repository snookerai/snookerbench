"""Associate measured outgoing target centres along competing pocket rays.

Known first-contact identity is required. A pocket hypothesis never supplies
an observation, and multiple supported pocket hypotheses remain ambiguous.
"""
import numpy as np
from routes import pockets


def outgoing_target(shot,rows,quad):
    if not shot.get('target_id'):return dict(status='unresolved_identity',hypotheses=[])
    anchor=np.asarray(shot['target_initial_pixel']);colour=shot['target_colour']
    seed=min((b for b in shot['ball_inventory'] if b['colour']==colour),
             key=lambda b:np.linalg.norm(np.array(b['pixel'])-anchor))
    radius=seed['radius_px']
    others=[np.array(b['pixel']) for b in shot['ball_inventory'] if b['colour']==colour and
            np.linalg.norm(np.array(b['pixel'])-anchor)>radius]
    candidates=[]
    for pocket in pockets(quad):
        delta=np.asarray(pocket['pixel'])-anchor;length=np.linalg.norm(delta);direction=delta/length
        measured=[];last=-1.;lasttime=None
        for row in rows:
            if not shot['strike_time_s']-.12<=row['time_s']<=shot['strike_time_s']+4:continue
            if row.get('view_eligible') is False:
                # End this same-camera hypothesis at the first cut.
                break
            options=[]
            for ball in row['balls']:
                if ball['colour']!=colour or ball['confidence']<.25:continue
                xy=np.array(ball['pixel']);d=xy-anchor;along=float(d@direction)
                perpendicular=float(np.linalg.norm(d-along*direction))
                if not max(8.,radius*.6)<along<length+25 or perpendicular>max(10.,radius*.8):continue
                if any(np.linalg.norm(xy-other)<radius*.8 for other in others):continue
                if along<last-3:continue
                if lasttime is not None and along-last>3500*(row['time_s']-lasttime)+15:continue
                options.append((perpendicular,along,ball))
            if not options:continue
            options.sort(key=lambda x:x[0])
            if len(options)>1 and abs(options[1][0]-options[0][0])<2 and abs(options[1][1]-options[0][1])>20:continue
            _,along,ball=options[0]
            measured.append(dict(time_s=row['time_s'],pixel=ball['pixel'],confidence=ball['confidence'],
                frame_index=row['frame_index'],pts=row['pts'],time_base=row['time_base'],radius_px=ball['radius_px'],
                **({'source_time_origin_s':row['source_time_origin_s']} if 'source_time_origin_s' in row else {}),
                observed=True,interpolated=False,proposal_method=ball.get('proposal_method','domain_detector'),
                source_field=row.get('source_field',0),field_time_estimated=True))
            last=along;lasttime=row['time_s']
        if len(measured)<3 or last<length-100:continue
        first=measured[:min(5,len(measured))];times=np.array([p['time_s'] for p in first])
        if times[-1]-times[0]<.07:continue
        xy=np.array([p['pixel'] for p in first]);coef=np.linalg.lstsq(np.c_[np.ones(len(first)),times-times[0]],xy,rcond=None)[0]
        velocity=coef[1];speed=np.linalg.norm(velocity)
        if speed<40:continue
        contacttime=times[0]-float((coef[0]-anchor)@velocity/(speed*speed))
        initial=coef[0]+velocity*(contacttime-times[0]);origin_error=float(np.linalg.norm(initial-anchor))
        residual=float(np.quantile(np.linalg.norm(np.c_[np.ones(len(first)),times-times[0]]@coef-xy,axis=1),.9))
        if origin_error>max(10,radius) or residual>8:continue
        if not shot['strike_time_s']-.08<contacttime<shot['strike_time_s']+2.5:continue
        candidates.append(dict(pocket=pocket,points=measured,contact_time_estimate_s=contacttime,
                               initial_origin_error_px=origin_error,initial_fit_residual_px=residual))
    return dict(status='unique_observed_pocket_ray' if len(candidates)==1 else 'unresolved',hypotheses=candidates)
