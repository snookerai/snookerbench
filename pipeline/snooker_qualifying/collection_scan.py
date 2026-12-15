"""Sample a segmented clip in its LOCAL PTS coordinate system."""
import argparse,json
from pathlib import Path
import av,cv2,numpy as np
from video import frames
from camera_gate import estimate_quad,view_score
from scan_scores import save


def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);a=p.parse_args();base=a.base.resolve()
    cfg=json.loads((base/'config.json').read_text());out=base/'source_scan';out.mkdir(exist_ok=True)
    with av.open(cfg['source']) as c:
        s=c.streams.video[0];rate=float(s.base_rate or s.guessed_rate)
        if (s.width,s.height)!=(1920,1080) or abs(rate-25)>1e-6:raise ValueError('Unsupported clip format; requires 1080p native 25 fps')
        duration=float(s.duration*s.time_base) if s.duration else c.duration/av.time_base
        origin=float((s.start_time or 0)*s.time_base)
    end=min(duration-.08,cfg['clip_duration_s'])
    offset=cfg['actual_source_start_s']+origin-cfg['output_video_first_pts']
    rows=[];calibration=[];next_sample=0;cv2.setNumThreads(1)
    for image,meta in frames(cfg['source'],0,end,25):
        t=meta['time_s'];folder=out/f"scoreboards/frame{cfg['frame']:02d}/crops";folder.mkdir(parents=True,exist_ok=True)
        crop=folder/f"{meta['frame_index']:08d}.jpg"
        if not cv2.imwrite(str(crop),image[918:1015],[cv2.IMWRITE_JPEG_QUALITY,95]):raise IOError(crop)
        rows.append(dict(originalTimeS=t,frameId=cfg['frame'],scoreImage=str(crop),scores=[None,None],activeSide=None,
            nativeFrameIndex=meta['frame_index'],sourcePTS=meta['pts'],timeBase=meta['time_base'],
            clipPath=cfg['source'],sourceMethod='segmented_clip_native_pts',localTimeS=t,
            longVideoTimeS=offset+t,sourceSHA256=cfg.get('source_sha256')))
        if t>=next_sample:
            next_sample=t+max(10,end/50)
            q=estimate_quad(image)
            if q is not None:
                # Exclude near-horizontal wide camera tables and tight closeups.
                top=(q[0][1]+q[1][1])/2;bottom=(q[2][1]+q[3][1])/2
                if 130<top<500 and 780<bottom<970 and bottom-top>380:
                    path=out/f'view-{len(calibration):03d}.jpg';cv2.imwrite(str(path),image)
                    calibration.append(dict(time_s=t,quad=q,image=str(path)))
        if len(rows)%240==0:
            save(out/'progress.json',dict(samples=len(rows),last_time_s=t,duration_s=end))
            print('SCAN',base.name,len(rows),round(t,1),flush=True)
    save(out/f"scoreboards/frame{cfg['frame']:02d}/rows.json",rows)
    gate=dict(status='unresolved',samples=calibration)
    if len(calibration)>=5:
        # Dominant geometry cluster; a minority alternate camera must not skew the median.
        arr=np.asarray([r['quad'] for r in calibration]);dist=np.max(np.linalg.norm(arr[:,None]-arr[None,:],axis=3),axis=2)
        medoid=int(np.argmax(np.sum(dist<45,axis=1)));keep=np.where(dist[medoid]<45)[0]
        if len(keep)>=5:
            q=np.median(arr[keep],axis=0).tolist()
            accepted=[calibration[i] for i in keep if view_score(cv2.imread(calibration[i]['image']),q)>=.72]
            if len(accepted)>=5:
                gate.update(status='automatic_consistent_main_view',corners=q,view_min_iou=.72,
                    supporting_samples=accepted,method='dominant_cloth_geometry_cluster',human_reviewed=False)
    save(out/'camera_calibration.json',gate)
    save(out/'summary.json',dict(samples=len(rows),source=cfg['source'],duration_s=end,source_time_origin_s=origin,
         source_time_offset_s=offset,original_source_time_mapping='source_time_offset_s + local_time_s',calibration_status=gate['status']))


if __name__=='__main__':main()
