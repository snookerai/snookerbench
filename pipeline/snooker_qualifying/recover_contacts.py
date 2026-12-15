"""Helpers for repairing unresolved P2 slots, preserving all other event coordinates.

Used by batch_contact.py. No model service is called; raw observations and
competing hypotheses are kept alongside the patched route.
"""
import copy,json
import cv2
import numpy as np


def save(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2))


def synchronize_target_metadata(result,previous):
    """A new local contact identity cannot inherit another object's pot line."""
    if (previous.get('target_id'),previous.get('target_colour')) != (result.get('target_id'),result.get('target_colour')):
        result['target_uid']=None
    seed=(result.get('contact_recovery') or {}).get('target',{}).get('pixel')
    line=(result.get('target_pot_line') or {}).get('points',[])
    if seed and len(line)==2 and np.linalg.norm(np.asarray(line[0]['pixel'])-seed)>8:
        result['target_pot_line']=None
        result['target_pot_line_review_status']='invalidated_after_contact_target_change'
    return result


def apply_recovery(route,recovery,target_id):
    """Patch one reserved slot; unrelated banks/rest and source gaps stay intact."""
    result=copy.deepcopy(route)
    if not recovery.get('contact'):return result
    if len(result['cue_points'])<2 or result['cue_points'][1]['pixel'] is not None:
        raise ValueError('Recovery is only for an existing unresolved P2 slot')
    p=copy.deepcopy(recovery['contact']);p['target_id']=target_id
    p.update(x=p['pixel'][0],y=p['pixel'][1],x_normalized=p['pixel'][0]/1920,y_normalized=p['pixel'][1]/1080)
    result['cue_points'][1]=p;result['event_route']['points'][1]=copy.deepcopy(p)
    result['contact_recovery']=copy.deepcopy(recovery)
    result['target_id']=target_id;result['target_colour']=recovery['target']['colour']
    result['ball_class']='red' if result['target_colour']=='red' else 'colour'
    result['target_review_status']='source_motion_supported_local_identity'
    if not route.get('target_id'):result['target_uid']=None # No invented cross-shot identity.
    result['training_eligible']=False
    result['comparison']=dict(old_points=sum(q['pixel'] is not None for q in route['cue_points']),semantic_baseline=True,event_slots=len(result['cue_points']),positioned_points=sum(q['pixel'] is not None for q in result['cue_points']))
    if p.get('pocket'):
        result['target_pot_line']=dict(status='measured_outgoing_pocket_support',points=[dict(name='q1',pixel=p['target_initial_pixel']),dict(name='q2',pixel=p['pocket']['pixel'])])
    synchronize_target_metadata(result,route)
    for edges in [result['cue_edges'],result['event_route']['edges']]:
        nodes={n['name']:n for n in result['cue_points']}
        for edge in edges:
            if 'p2' not in [edge['start'],edge['end']]:continue
            a,b=nodes[edge['start']],nodes[edge['end']]
            gap=a['pixel'] is None or b['pixel'] is None
            if not gap:gap=any(g['window'][0]<b['time_s'] and g['window'][1]>a['time_s'] for g in result['event_route']['gaps'])
            edge['status']='unresolved' if gap else 'event_geometry'
            if edge['start']=='p1':edge['missing_measurement_display']='dashed_geometric_inference'
    result['event_route']['blockers']=[b for b in result['event_route']['blockers'] if b!='first_contact_unresolved']
    result['event_route']['complete_candidate']=not result['event_route']['blockers']
    return result


def local_id(shot,index):
    if shot.get('target_id'):return shot['target_id']
    seed=shot['ball_inventory'][index]
    seeds=sorted([b for b in shot['ball_inventory'] if b['colour']==seed['colour'] and b.get('confidence',0)>=.5 and not b.get('proposal_method')],key=lambda b:(b['pixel'][0],b['pixel'][1]))
    rank=min(range(len(seeds)),key=lambda i:np.linalg.norm(np.array(seeds[i]['pixel'])-seed['pixel']))+1
    return f'{seed["colour"]}-{rank:02d}'


def evidence_image(root,case,result,out):
    folder=root/'wide/source_frames'/case
    if not folder.exists():folder=root/'source_frames'/case
    frames=json.loads((folder/'frames.json').read_text());p=result['contact'];tc=p['time_s']
    chosen=[]
    for offset in [-.08,-.04,0,.04,.08]:
        options=[f for f in frames if result['camera_cut_s'] is None or f['time_s']<result['camera_cut_s']]
        frame=min(options,key=lambda f:abs(f['time_s']-tc-offset))
        if frame not in chosen:chosen.append(frame)
    tiles=[];metadata=[]
    for frame in chosen:
        im=cv2.imread(str(folder/frame['file']));box=frame['box'];px,py=np.array(p['pixel'])-[box[0],box[1]]
        x0=max(0,int(px)-150);y0=max(0,int(py)-105);x1=min(im.shape[1],int(px)+150);y1=min(im.shape[0],int(py)+105)
        point=tuple(np.round([px,py]).astype(int));cv2.drawMarker(im,point,(255,255,255),cv2.MARKER_CROSS,15,1)
        # Cross is the inferred cue centre at contact, not a per-frame detection.
        crop=im[y0:y1,x0:x1];scale=min(400/crop.shape[1],280/crop.shape[0]);crop=cv2.resize(crop,None,fx=scale,fy=scale)
        tile=np.zeros((320,400,3),np.uint8);tile[34:34+crop.shape[0],:crop.shape[1]]=crop
        cv2.putText(tile,f'{frame["time_s"]:.2f}s  P2 cross',(8,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
        tiles.append(tile);metadata.append(dict(frame,original_source_crop=str(folder/frame['file'])))
    cv2.imwrite(str(out/'contact_frames.jpg'),np.hstack(tiles),[cv2.IMWRITE_JPEG_QUALITY,96]);save(out/'contact_frames.json',metadata)
