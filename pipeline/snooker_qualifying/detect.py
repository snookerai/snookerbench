"""Fast source-window ball detection, using the frozen domain model."""
import argparse
import json
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from video import frames
from scan_scores import save
from batch_checks import normalized_windows, detection_roi, check_config


def detect(source,windows,out,weights,quad,stride=1,imgsz=1280,batch=12,device=0,field=None,view_min_iou=None):
    if stride < 1 or batch < 1 or imgsz < 1 or field not in (None, 0):
        raise ValueError('Invalid detection stride/batch/imgsz/field')
    windows=normalized_windows(windows)
    x0,y0,x1,y1=detection_roi(quad,field)
    # The geometry and temporal gates currently assume 1080p / 25 native fps.
    import av
    with av.open(str(source)) as container:
        stream=container.streams.video[0]
        if (stream.width,stream.height)!=(1920,1080) or abs(float(stream.base_rate or stream.guessed_rate)-25)>1e-6:
            raise ValueError('This pipeline requires 1920x1080 at 25 native fps; recalibrate before using another format')
    out=Path(out)
    if out.exists():raise FileExistsError(out)
    cv2.setNumThreads(1);torch.set_num_threads(2)
    started=time.perf_counter();model=YOLO(str(weights));load=time.perf_counter()-started
    q=np.asarray(quad,np.float32)
    # The original frame is retained for export. Cropping only changes model input.
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    pending=[];metadata=[];count=0;inference=0.;decode=0.;view_rejected=0
    def flush(writer):
        nonlocal count,inference
        if not pending:return
        ts=time.perf_counter()
        result=model.predict(pending,imgsz=imgsz,conf=.18,iou=.5,device=torch.device(f'cuda:{device}'),
                             half=True,batch=batch,verbose=False)
        torch.cuda.synchronize(device);inference+=time.perf_counter()-ts
        for r,meta,input_image in zip(result,metadata,pending):
            balls=[]
            for box,conf,cl in zip(r.boxes.xyxy.cpu().numpy(),r.boxes.conf.cpu().numpy(),r.boxes.cls.cpu().numpy()):
                a,b,c,d=map(float,box);pixel=[(a+c)/2+x0,(b+d)/2+y0]
                if cv2.pointPolygonTest(q,tuple(pixel),False)<0:continue
                name=str(r.names[int(cl)]).lower().replace(' ','_')
                if name in ['white','white_ball','cue']:name='cue_ball'
                balls.append(dict(colour=name,pixel=pixel,confidence=float(conf),
                                  radius_px=min(c-a,d-b)/2,box=[a+x0,b+y0,c+x0,d+y0]))
            if field is not None:
                from colour_regions import colour_regions
                small=cv2.resize(input_image,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
                for colour in ['red','black']:
                    for b in colour_regions(small,colour):
                        pixel=[b['pixel'][0]*2+x0,b['pixel'][1]*2+y0]
                        radius=b['radiusPx']*2
                        if radius>22 or cv2.pointPolygonTest(q,tuple(pixel),False)<0:continue
                        if any(distance_sq(c['pixel'],pixel)<max(10,radius)**2 for c in balls):continue
                        balls.append(dict(colour=colour,pixel=pixel,confidence=b['confidence'],
                            radius_px=radius,proposal_method=b['proposalMethod']+'_half_scale',
                            identity_requires_temporal_check=True))
            row=dict(meta,balls=balls)
            writer.write(json.dumps(row)+'\n');count+=1
        pending.clear();metadata.clear()
        if count%240==0:
            writer.flush();save(out/'status.json',dict(frames=count,elapsed_s=time.perf_counter()-started))
            print('DETECT',count,round(time.perf_counter()-started,2),flush=True)
    with (out/'detections.jsonl').open('w') as writer:
        for wi,(lo,hi) in enumerate(windows):
            iterator=iter(frames(source,lo,hi,stride))
            while True:
                ts=time.perf_counter()
                try:im,meta=next(iterator)
                except StopIteration:break
                decode+=time.perf_counter()-ts
                if view_min_iou is not None:
                    from camera_gate import view_score
                    score=view_score(im,quad)
                    meta=dict(meta,view_eligible=score>=view_min_iou,cloth_geometry_iou=score)
                    if not meta['view_eligible']:
                        flush(writer)
                        writer.write(json.dumps(dict(meta,balls=[],window_id=wi))+'\n')
                        count+=1;view_rejected+=1
                        continue
                cropped=im[y0:y1,x0:x1].copy()
                if field is not None:
                    from probe_fields import bob
                    if y0%2:raise ValueError('Field crop must start on an even original scanline')
                    cropped=bob(cropped,field)
                    meta=dict(meta,source_field=field,field_time_estimated=False,
                              processing='source_field_scanlines_with_linear_vertical_resampling')
                pending.append(cropped);metadata.append(dict(meta,window_id=wi))
                if len(pending)>=batch:flush(writer)
            flush(writer)
    if count==0:raise ValueError('No source frames decoded; detection is incomplete')
    summary=dict(frames=count,source=str(source),windows=windows,stride=stride,imgsz=imgsz,batch=batch,
        roi=[x0,y0,x1,y1],model=str(weights),model_names=model.names,
        elapsed_s=time.perf_counter()-started,load_s=load,decode_s=decode,inference_s=inference,
        decode_method='original_native_frames_preserving_PTS' if field is None else 'top_source_field_at_native_PTS',
        source_field=field,view_rejected_frames=view_rejected,view_min_iou=view_min_iou,completed=True)
    save(out/'summary.json',summary);print(json.dumps(summary),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--stride',type=int,default=5)
    p.add_argument('--imgsz',type=int,default=1280);p.add_argument('--device',type=int,default=0)
    p.add_argument('--batch',type=int,default=12)
    p.add_argument('--field',type=int,choices=[0])
    args=p.parse_args();cfg=json.loads(args.config.read_text())
    check_config(cfg)
    detect(cfg['source'],cfg['windows'],args.out,cfg['ball_model'],cfg['table_corners'],
           stride=args.stride,imgsz=args.imgsz,batch=args.batch,device=args.device,field=args.field,
           view_min_iou=cfg.get('view_min_iou'))


def distance_sq(a,b):return (a[0]-b[0])**2+(a[1]-b[1])**2


if __name__=='__main__':main()
