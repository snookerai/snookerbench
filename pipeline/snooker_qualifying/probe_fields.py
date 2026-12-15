import argparse
import json
from pathlib import Path
import cv2
import torch
from ultralytics import YOLO
from video import frames
from scan_scores import save


_GRIDS={}


def bob(im,field):
    import numpy as np
    h,w=im.shape[:2];key=(h,w,field)
    if key not in _GRIDS:
        x,y=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))
        _GRIDS[key]=(x,(y-field)/2)
    x,y=_GRIDS[key]
    return cv2.remap(im[field::2],x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)


def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);a=p.parse_args();r=a.base
    cfg=json.loads((r/'config.json').read_text());out=r/'field_probe';out.mkdir(exist_ok=True)
    cv2.setNumThreads(1);torch.set_num_threads(2);m=YOLO(cfg['ball_model']);records=[]
    for lo,hi in [(5986.68,5987.16),(6003.2,6003.8),(6050.6,6051.2)]:
        for im,meta in frames(cfg['source'],lo,hi):
            ims=[im,bob(im,0),bob(im,1)]
            results=m.predict([x[204:946,340:1584] for x in ims],imgsz=1600,conf=.12,
                              device=torch.device('cuda:0'),half=True,verbose=False)
            row=dict(time_s=meta['time_s'],modes=[])
            for mode,result in zip(['raw','field0','field1'],results):
                balls=[]
                for b,c,k in zip(result.boxes.xyxy.cpu().numpy(),result.boxes.conf.cpu().numpy(),result.boxes.cls.cpu().numpy()):
                    if result.names[int(k)] not in ['white','red','blue','black']:continue
                    balls.append(dict(colour=result.names[int(k)],pixel=[float((b[0]+b[2])/2+340),float((b[1]+b[3])/2+204)],confidence=float(c)))
                row['modes'].append(dict(mode=mode,balls=balls))
            records.append(row)
            if 5986.7<meta['time_s']<5986.76:cv2.imwrite(str(out/'raw.jpg'),im);cv2.imwrite(str(out/'field0.jpg'),ims[1])
    save(out/'results.json',records)
    print(json.dumps([dict(time=x['time_s'],cue_counts={v['mode']:sum(b['colour']=='white' and b['confidence']>.35 for b in v['balls']) for v in x['modes']}) for x in records]))


if __name__=='__main__':main()
