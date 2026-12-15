"""Select an earlier real pre-shot image with matching balls and less occlusion.

This is selection, never background reconstruction. Failure retains the original
pre-shot frame and an explicit quality flag.
"""
import argparse
import json
import math
from pathlib import Path
import cv2
import numpy as np
from assemble import draw_segments
from scan_scores import save
from video import frame_at


def cloth_occlusion(im,quad,balls):
    mask=np.zeros(im.shape[:2],np.uint8)
    cv2.fillConvexPoly(mask,np.round(quad).astype(np.int32),255)
    mask=cv2.erode(mask,np.ones((21,21),np.uint8))
    for b in balls:
        cv2.circle(mask,tuple(np.round(b['pixel']).astype(int)),int(b['radius_px']+7),0,-1)
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    cloth=(hsv[:,:,0]>=30)&(hsv[:,:,0]<=90)&(hsv[:,:,1]>=65)&(hsv[:,:,2]>=35)
    foreign=((~cloth)&(mask>0)).astype(np.uint8)
    # Connected area suppresses tiny compression noise but retains cue/arms.
    n,_,stats,_=cv2.connectedComponentsWithStats(foreign)
    return int(sum(s[cv2.CC_STAT_AREA] for s in stats[1:] if s[cv2.CC_STAT_AREA]>=40))


def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True)
    p.add_argument('--delivery',default='final');a=p.parse_args()
    b=a.base;out=b/a.delivery;cfg=json.loads((b/'config.json').read_text())
    shots=json.loads((out/'shots.json').read_text())
    scout=[json.loads(x) for x in (b/'scout/detections.jsonl').open()]
    tiles=[];audit=[]
    for i,s in enumerate(shots):
        if not s.get('pre_image'):continue
        refs=[x for x in s['ball_inventory'] if x['confidence']>=.65 and not x.get('proposal_method')]
        cues=[x for x in s['ball_inventory'] if x['colour']=='cue_ball' and x['confidence']>=.3]
        lo=shots[i-1]['score_time_s'] if i else cfg['windows'][0][0]
        candidates=[]
        for row in scout:
            if row.get('view_eligible') is False:continue
            if not lo<=row['time_s']<s['pre_image_time_s']:continue
            balls=[x for x in row['balls'] if x['confidence']>=.45]
            def matches(ref):
                return any(x['colour']==ref['colour'] and math.dist(x['pixel'],ref['pixel'])<7 for x in balls)
            if len(cues)!=1 or not matches(cues[0]):continue
            if s.get('target_initial_pixel') and not any(x['colour']==s['target_colour'] and
                math.dist(x['pixel'],s['target_initial_pixel'])<7 for x in balls):continue
            score=sum(matches(ref) for ref in refs)
            if score>=len(refs)-1:candidates.append((score,row))
        if candidates:
            best_score=max(x[0] for x in candidates)
            candidates=[r for score,r in candidates if score==best_score]
            # Three real moments span the eligible stationary interval.
            candidates=[candidates[j] for j in sorted({0,len(candidates)//2,len(candidates)-1})]
        else:candidates=[]
        original=cv2.imread(str(out/s['pre_image']))
        original_score=cloth_occlusion(original,cfg['table_corners'],s['ball_inventory'])
        best=(original_score,original,s['pre_image_source'],s['ball_inventory'])
        evaluated=[]
        for row in candidates:
            image,meta=frame_at(cfg['source'],row['time_s'])
            value=cloth_occlusion(image,cfg['table_corners'],row['balls'])
            evaluated.append(dict(time_s=meta['time_s'],occlusion_pixels=value))
            if value<best[0]:best=(value,image,meta,row['balls'])
        value,image,meta,balls=best
        assert meta['time_s']<s['strike_time_s']
        path=out/s['id']/'clean_pre.jpg';cv2.imwrite(str(path),image,[cv2.IMWRITE_JPEG_QUALITY,98])
        overlay=image.copy();draw_segments(overlay,s['cue_track'],(0,230,255));draw_segments(overlay,s['target_track'],(255,100,0))
        if s.get('target_initial_pixel'):
            cv2.circle(overlay,tuple(np.round(s['target_initial_pixel']).astype(int)),18,(0,0,255),3)
        cv2.imwrite(str(path.with_name('clean_overlay.jpg')),overlay,[cv2.IMWRITE_JPEG_QUALITY,94])
        s.update(clean_pre_image=f'{s["id"]}/clean_pre.jpg',clean_pre_image_time_s=meta['time_s'],
                 clean_pre_image_source=meta,clean_pre_selection='same_ball_layout_low_noncloth_area_real_frame',
                 clean_pre_review_status='awaiting_visual_review',clean_pre_occlusion_pixels=value)
        save(out/s['id']/'shot.json',s)
        audit.append(dict(id=s['id'],selected_time_s=meta['time_s'],original_time_s=s['pre_image_time_s'],
                          before_occlusion_pixels=original_score,after_occlusion_pixels=value,candidates=evaluated))
        tile=cv2.resize(image,(480,270));cv2.rectangle(tile,(0,0),(480,25),(255,255,255),-1)
        cv2.putText(tile,f'{s["id"]} {meta["time_s"]:.2f}s mask={value}',(6,18),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),1)
        tiles.append(tile)
        print('CLEAN',s['id'],original_score,value,meta['time_s'],flush=True)
    for page in range((len(tiles)+11)//12):
        subset=tiles[page*12:(page+1)*12]
        while len(subset)%3:subset.append(np.full_like(subset[0],255))
        sheet=np.concatenate([np.concatenate(subset[j:j+3],axis=1) for j in range(0,len(subset),3)],axis=0)
        cv2.imwrite(str(out/f'clean_contact_{page}.jpg'),sheet)
    save(out/'shots.json',shots);save(out/'clean_pre_audit.json',audit)


if __name__=='__main__':main()
