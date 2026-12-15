"""Rebuild evidence by sequential decoding; keep original inference and v1 exports."""
import argparse
import copy
import csv
import hashlib
import json
import math
from pathlib import Path


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def read_requested_frames(path, indices):
    import cv2
    wanted=set(indices)
    if not wanted: return {}
    if any(not isinstance(i,int) or i<0 for i in wanted): raise ValueError('Invalid frame index')
    cap=cv2.VideoCapture(str(path)); found={}
    if not cap.isOpened(): raise ValueError('Video cannot be opened')
    try:
        for index in range(max(wanted)+1):
            ok,frame=cap.read()
            if not ok: raise ValueError(f'Video ended before frame {index}')
            if index in wanted: found[index]=frame
    finally: cap.release()
    return found


def consolidate(points,width,height):
    if len(points)<=3: return copy.deepcopy(points)
    groups=[]
    for p in points[1:-1]:
        if (groups and p['time_sec']-groups[-1][0]['time_sec'] <= .12+1e-6
            and math.dist((p['x'],p['y']),(groups[-1][0]['x'],groups[-1][0]['y'])) <= math.hypot(width,height)*.009):
            groups[-1].append(p)
        else: groups.append([p])
    result=[copy.deepcopy(points[0])]
    for group in groups:
        chosen=copy.deepcopy(max(group,key=lambda p:p.get('turn_angle_deg') or 0))
        if len(group)>1:
            chosen['merged_source_frames']=[p['frame_index'] for p in group]
            chosen['merge_note']='Nearby geometric samples grouped for display; not proof of one physical contact'
        result.append(chosen)
    result.append(copy.deepcopy(points[-1]))
    for i,p in enumerate(result,1): p['name']=f'p{i}'
    return result


def diagram(frame,points,title):
    import cv2
    import numpy as np
    height,width=frame.shape[:2];pad=80
    image=np.zeros((height+pad,width,3),np.uint8);image[pad:]=frame
    xy=np.rint([[p['x'],p['y']+pad] for p in points]).astype(np.int32)
    cv2.polylines(image,[xy],False,(15,15,15),8,cv2.LINE_AA)
    cv2.polylines(image,[xy],False,(255,255,255),4,cv2.LINE_AA)
    occupied=[]
    for p,(x,y) in zip(points,xy):
        color=(255,255,255) if p['model_visible'] else (0,170,255)
        cv2.circle(image,(int(x),int(y)),6,color,-1,cv2.LINE_AA)
        tx=int(max(8,min(width-100,x+16)));ty=int(max(pad+35,min(height+pad-20,y-18)))
        while any(abs(tx-a)<70 and abs(ty-b)<35 for a,b in occupied):
            ty+=38
        occupied.append((tx,ty))
        for c,t in [((0,0,0),6),(color,2)]: cv2.putText(image,p['name'],(tx,ty),cv2.FONT_HERSHEY_SIMPLEX,1.1,c,t,cv2.LINE_AA)
    cv2.putText(image,title,(16,32),cv2.FONT_HERSHEY_SIMPLEX,.8,(255,255,255),2,cv2.LINE_AA)
    cv2.putText(image,'Geometric candidates; white = model visible; orange = model estimate',(16,62),cv2.FONT_HERSHEY_SIMPLEX,.6,(210,210,210),1,cv2.LINE_AA)
    return image


def process(clip):
    import cv2
    original=clip/'shots/keypoints.json'
    if not original.exists(): return None
    target=clip/'shots_v2'
    fingerprint={'input_sha256':digest(original),'code_sha256':digest(__file__)}
    if target.exists():
        receipt=json.loads((target/'receipt.json').read_text())
        if receipt['fingerprint']!=fingerprint: raise ValueError('Changed postprocess input/code; use a new version')
        for name,value in receipt['files'].items():
            if digest(target/name)!=value: raise ValueError('Changed postprocess artifact')
        return json.loads((target/'keypoints.json').read_text())
    data=json.loads(original.read_text());width,height=data['width'],data['height']
    needed=set()
    for shot in data['shots']:
        shot['original_points']=copy.deepcopy(shot['points'])
        shot['points']=consolidate(shot['points'],width,height)
        needed.add(shot['start_frame'])
        needed.update(p['frame_index'] for p in shot['points'])
    frames=read_requested_frames(data['source_video'],needed)
    target.mkdir()
    flat=[]
    for shot in data['shots']:
        sid=shot['shot_id'];before=frames[shot['start_frame']]
        cv2.imwrite(str(target/(sid+'_before.jpg')),before)
        cv2.imwrite(str(target/(sid+'.png')),diagram(before,shot['points'],clip.name+' / '+sid))
        shot['diagram']=sid+'.png';shot['before_image']=sid+'_before.jpg'
        shot['evidence_frame_method']='sequential_decode_zero_based_frame_index_no_seek'
        for p in shot['points']:
            img=frames[p['frame_index']].copy()
            cv2.circle(img,(round(p['x']),round(p['y'])),18,(255,255,255),2,cv2.LINE_AA)
            name=f'{sid}_{p["name"]}_frame-{p["frame_index"]:05d}.jpg'
            cv2.imwrite(str(target/name),img);p['evidence_image']=name
            flat.append(dict(shot_id=sid,**p))
    data['postprocess_version']='v2_sequential_evidence_group_near_turns'
    data['diagram_header_height']=80
    data['input_keypoints_sha256']=fingerprint['input_sha256']
    (target/'keypoints.json').write_text(json.dumps(data,indent=2,ensure_ascii=False))
    fields=sorted(set().union(*(set(r) for r in flat))) if flat else ['shot_id','name','frame_index','x','y']
    with (target/'keypoints.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(flat)
    receipt=dict(fingerprint=fingerprint,files={p.name:digest(p) for p in target.iterdir() if p.is_file()})
    (target/'receipt.json').write_text(json.dumps(receipt,indent=2))
    return data


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    root=a.run/'tracking';summary=[]
    completed=set(json.loads((root/'run.json').read_text())['completed_clips'])
    for clip in sorted(root.glob('segment-*')):
        if clip.name not in completed: continue
        data=process(clip)
        if data is None: continue
        summary.append({'name':clip.name,'shots':data['shot_count'],'complete':sum(s['p1_has_preceding_rest'] and s['ends_at_rest'] for s in data['shots'])})
    (a.run/'postprocess_v2.json').write_text(json.dumps(dict(clips=summary,script_sha256=digest(__file__),evidence_method='sequential'),indent=2))
    print(json.dumps(summary))


if __name__=='__main__': main()
