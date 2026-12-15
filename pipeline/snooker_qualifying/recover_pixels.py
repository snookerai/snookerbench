"""Recover source-measured cue centres in missing detector intervals.

White ellipse proposals require both temporal shoulders. No fitted centre is
exported as an observation. Ball/person occlusion is retained when no source
silhouette exists.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from video import frames
from probe_fields import bob
from scan_scores import save


def white_regions(image,quad):
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    mask=cv2.inRange(hsv,(0,0,135),(179,95,255))
    inside=np.zeros(mask.shape,np.uint8)
    cv2.fillConvexPoly(inside,np.round(quad).astype(np.int32),255)
    inside=cv2.erode(inside,np.ones((9,9),np.uint8))
    mask=cv2.bitwise_and(mask,inside)
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    result=[]
    for contour in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]:
        area=cv2.contourArea(contour)
        if len(contour)<8 or not 90<area<3500:continue
        (x,y),axes,angle=cv2.fitEllipse(contour);small,big=sorted(axes)
        if not 10<small<38 or big>100 or big/small>4:continue
        coverage=area/(np.pi*small*big/4)
        if not .65<coverage<1.2:continue
        result.append(dict(colour='cue_ball',pixel=[float(x),float(y)],radius_px=small/2,
                           confidence=.45,proposal_method='source_white_ellipse_temporally_gated',
                           ellipse_axes=list(axes),source_measurement=True))
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True)
    p.add_argument('--input',default='fine_verified');p.add_argument('--out',default='recovered_v2')
    a=p.parse_args();b=a.base;out=b/a.out;out.mkdir(exist_ok=False)
    cfg=json.loads((b/'config.json').read_text())
    rows=[json.loads(x) for x in (b/a.input/'detections.jsonl').open()]
    byindex={r['frame_index']:r for r in rows};quad=np.array(cfg['table_corners'],np.float32)
    reliable={}
    for r in rows:
        if r.get('view_eligible') is False:continue
        cc=[x for x in r['balls'] if x['colour']=='cue_ball' and x['confidence']>=.35]
        if len(cc)==1:reliable[r['frame_index']]=cc[0]
    tasks={};gaps=[]
    for window in sorted({r['window_id'] for r in rows}):
        rr=[r for r in rows if r['window_id']==window];known=[r for r in rr if r['frame_index'] in reliable]
        for left,right in zip(known,known[1:]):
            ia,ib=left['frame_index'],right['frame_index']
            if ib-ia<2 or ib-ia>26:continue
            if any(byindex.get(k,{}).get('view_eligible') is False for k in range(ia,ib+1)):continue
            pa=np.array(reliable[ia]['pixel']);pb=np.array(reliable[ib]['pixel'])
            for k in range(ia+1,ib):
                if k not in byindex:continue
                # Broad gated region permits acceleration/contact; competing
                # silhouettes remain ambiguous rather than pick by colour alone.
                tasks[k]=dict(left=ia,right=ib,prediction=(pa+(pb-pa)*(k-ia)/(ib-ia)).tolist(),
                              gate=max(22.,min(90.,np.linalg.norm(pb-pa)*.30+15)))
            gaps.append([left['time_s'],right['time_s']])
    windows=[]
    for lo,hi in gaps:
        if windows and lo<=windows[-1][1]+1:windows[-1][1]=max(hi,windows[-1][1])
        else:windows.append([lo,hi])
    accepted=[];rejected=[]
    for lo,hi in windows:
        for im,meta in frames(cfg['source'],lo,hi):
            k=meta['frame_index']
            if k not in tasks:continue
            task=tasks[k];r=byindex[k]
            props=white_regions(bob(im,0),quad)
            scored=sorted([(float(np.linalg.norm(np.array(x['pixel'])-task['prediction'])),j)
                           for j,x in enumerate(props)])
            viable=[z for z in scored if z[0]<task['gate']]
            if len(viable)!=1:
                rejected.append(dict(time_s=r['time_s'],reason='no_unique_source_silhouette',count=len(viable)))
                continue
            dist,j=viable[0];proposal=props[j]
            # Retain original weak neural evidence; the contour is a separate
            # measured proposal and never alters its original confidence.
            proposal.update(temporal_gate=task,association_distance_px=dist)
            r['balls'].append(proposal)
            accepted.append(dict(time_s=r['time_s'],frame_index=k,pixel=proposal['pixel'],
                                 proposal_method=proposal['proposal_method'],gate=task))
    with (out/'detections.jsonl').open('w') as f:
        for r in rows:f.write(json.dumps(r)+'\n')
    save(out/'recovery_audit.json',dict(requested_missing_frames=len(tasks),measured_recoveries=accepted,
        rejected=rejected,model_service_calls=0,source_field=0,
        note='Temporally gated source ellipse proposals; not independently annotated truth.'))
    print(json.dumps(dict(requested=len(tasks),recovered=len(accepted),rejected=len(rejected))),flush=True)


if __name__=='__main__':main()
