"""YOLO-seeded TAPNext++ pilot; new outputs only, source annotations stay read-only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time


def select_inputs(state, manifest):
    standard = {c['id'] for c in state['categories'] if c['name'] == '标准俯瞰'}
    replay = {c['id'] for c in state['categories'] if '回放' in c['name']}
    selected = []
    for item in manifest:
        sid = item['segment_id']
        a = state['scenes'].get(sid, {})
        if a.get('last_source') == 'human' and not (a.get('human_label') or a.get('final_label')):
            continue
        label = a.get('human_label') or a.get('final_label') or a.get('manifest_label')
        if label not in standard or item['kind'] != 'normal' or replay.intersection(a.get('auxiliary_labels', [])):
            continue
        selected.append(dict(name=sid, path=item['clip_path'], expected_sha256=item.get('clip_sha256'),
            source_start_frame=item['source_start_frame'], source_end_frame_exclusive=item['source_end_frame_exclusive'],
            frame_count=item['frame_count'], label=label, label_name='标准俯瞰',
            label_provenance='current_human' if a.get('human_label') else 'inherited_manifest',
            review_status=a.get('review_status'), annotation_revision=state.get('revision')))
    return selected


def cue_candidates(boxes, polygon, threshold):
    import cv2
    import numpy as np
    contour = np.asarray(polygon, dtype=np.float32)
    result = []
    for b in boxes:
        x, y = b['center']
        if b['name'] != 'cue_ball' or b['confidence'] < threshold:
            continue
        if cv2.pointPolygonTest(contour, (float(x), float(y)), False) < 0:
            continue
        x0,y0,x1,y1 = b['xyxy']
        radius = min(x1-x0,y1-y0)/2
        if not 3 <= radius <= 30:
            continue
        result.append(dict(xy=[float(x),float(y)], radius=float(radius), confidence=float(b['confidence'])))
    return result


class YoloSeed:
    """Only localize at initialization/reacquisition; tracker handles every later frame."""
    def __init__(self, cache, audit):
        from snooker_yolo import Detector
        self.detector = Detector(device='0', batch=1)
        self.detector._load(cache)
        self.audit = audit
        self.clip = None
        self.calls = 0

    def __call__(self, frame, config):
        import cv2
        import numpy as np
        from snooker_yolo.api import relaxed_nms
        from snooker_yolo.geometry import decode_predictions
        from detector import Candidate
        with relaxed_nms():
            balls = self.detector._models['balls'].predict(frame, device='0', imgsz=1600, conf=.12, half=True, verbose=False)[0]
            table = self.detector._models['table'].predict(frame, device='0', imgsz=896, conf=.15, half=True, verbose=False)[0]
        b, t = decode_predictions(balls, table)
        valid = [x for x in t if x['clothCornersTLTRBRBL'] is not None]
        polygon = max(valid,key=lambda x:x['confidence'])['clothCornersTLTRBRBL'] if valid else None
        mask = np.zeros(frame.shape[:2],np.uint8)
        crop = None
        candidates = []
        if polygon:
            poly = np.asarray(polygon,np.float32)
            if cv2.contourArea(poly) >= .12*mask.size and np.isfinite(poly).all():
                cv2.fillConvexPoly(mask,np.rint(poly).astype(np.int32),255)
                x,y,w,h = cv2.boundingRect(poly)
                crop = (max(0,x-16),max(0,y-16),min(frame.shape[1],x+w+16),min(frame.shape[0],y+h+16))
                compact=[dict(name=v['colour'],confidence=v['confidence'],center=v['boxCentrePixel'],xyxy=v['boxXYXY']) for v in b]
                candidates=cue_candidates(compact,polygon,config.min_score)
        with self.audit.open('a') as f:
            f.write(json.dumps(dict(clip=self.clip,call=self.calls,balls=b,tables=t,selected=candidates,crop=crop),ensure_ascii=False)+'\n')
        self.calls += 1
        return mask,crop,[Candidate(x['xy'][0],x['xy'][1],x['radius'],x['confidence']) for x in candidates]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--tools',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--segments',nargs='+',required=True)
    parser.add_argument('--annotation-state',type=Path,required=True,
        help='annotation_state.json exported by the camera-annotation tool (read only)')
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Use a new output directory; existing results are immutable')
    os.environ.setdefault('YOLO_OFFLINE','true')
    os.environ.setdefault('YOLO_AUTOINSTALL','false')
    framework=args.tools/'snooker_ball_tracking'
    sys.path.insert(0,str(framework))
    sys.path.insert(0,str(args.tools/'snooker_result_pack'))
    vendor=next((framework/'vendor').glob('tapnet-*'))
    sys.path.insert(0,str(vendor))
    from detector import Config
    import pipeline
    from tapnext_adapter import TapNextAdapter
    from keypoints import process_scene
    state_path=args.annotation_state
    state_text=state_path.read_bytes()
    state=json.loads(state_text)
    manifest_path=args.project/'manifest.labels.json'
    manifest=json.loads(manifest_path.read_text())
    cohort=select_inputs(state,manifest)
    index={x['name']:x for x in cohort}
    missing=set(args.segments)-set(index)
    if missing:
        raise ValueError('Requested clips are not standard overhead: '+str(missing))
    items=[index[n] for n in args.segments]
    for item in items:
        if pipeline.sha256(item['path']) != item['expected_sha256']:
            raise ValueError('Video hash changed: '+item['name'])
    args.output.mkdir(parents=True)
    snapshot=args.output/'annotation_state_snapshot.json'
    snapshot.write_bytes(state_text)
    pipeline.atomic_json(args.output/'cohort.json',cohort)
    input_path=args.output/'pilot_inputs.json'
    pipeline.atomic_json(input_path,dict(annotation_state=str(snapshot),clips=items))
    pipeline.atomic_json(args.output/'status.json',dict(status='loading',selected=[x['name'] for x in items],total=len(items)))
    weights=framework/'models/tapnextpp_512.ckpt'
    if pipeline.sha256(weights) != '6cd0e793fdcface3063d63f8ed3819bcf74c2c0468fe1fef85acee4de2f3609f':
        raise ValueError('Tracker checkpoint hash mismatch')
    results={}
    started=time.time()
    try:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable')
        free,total=torch.cuda.mem_get_info()
        if free < 5 * 1024**3:
            raise RuntimeError('Less than 5 GiB GPU memory free; defer instead of disturbing existing jobs')
        torch.cuda.set_per_process_memory_fraction(.28)
        seed=YoloSeed(args.output/'.yolo_cache',args.output/'seed_detections.jsonl')
        tracker=TapNextAdapter(weights)
        import torch
        provenance=dict(model='TAPNext++512',initializer='snooker-yolo',yolo_models=seed.detector.specs,
            checkpoint_sha256=pipeline.sha256(weights),annotation_revision=state['revision'],
            adapter_sha256=pipeline.sha256(__file__),keypoints_sha256=pipeline.sha256(args.tools/'snooker_result_pack/keypoints.py'),
            vendor_sha256={str(p.relative_to(vendor)):pipeline.sha256(p) for p in sorted((vendor/'tapnet').rglob('*.py'))},
            torch=torch.__version__,cuda_runtime=torch.version.cuda,device=tracker.device_name,
            selection='current human label overrides inherited manifest; normal standard overhead only',
            initializer_frequency='initialization and reacquisition only; every following frame uses TAPNext++')
        pipeline.detect=seed
        original=pipeline.process_clip
        def process(item,target,config,tracker):
            seed.clip=item['name']
            summary=original(item,target,config,tracker)
            if summary['frame_count'] != item['frame_count']:
                raise ValueError('Decoded count differs from frozen manifest')
            data=process_scene(target/'tracks.csv',item['path'],target/'shots')
            for shot in data['shots']:
                shot['source_start_frame']=item['source_start_frame']+shot['start_frame']
                shot['source_end_frame_inclusive']=item['source_start_frame']+shot['end_frame']
                for point in shot['points']:
                    point['source_frame_index']=item['source_start_frame']+point['frame_index']
            data['source_segment']=item
            pipeline.atomic_json(target/'shots/keypoints.json',data)
            summary['shot_count']=data['shot_count']
            summary['complete_rest_to_rest_candidates']=sum(s['p1_has_preceding_rest'] and s['ends_at_rest'] for s in data['shots'])
            summary['seed_source']='yolo_unique_cue_ball'
            summary['artifacts_sha256'].update({str(p.relative_to(target)):pipeline.sha256(p) for p in sorted((target/'shots').iterdir()) if p.is_file()})
            pipeline.atomic_json(target/'summary.json',summary)
            results[item['name']]=data
            pipeline.atomic_json(args.output/'status.json',dict(status='running',completed=len(results),total=len(items),elapsed_seconds=time.time()-started))
            return summary
        pipeline.process_clip=process
        config=Config(strict_ball_check=False,min_score=.35)
        run=pipeline.run(input_path,args.output/'tracking',config,tracker,provenance=provenance)
        pipeline.atomic_json(args.output/'status.json',dict(status='complete',completed=len(results),total=len(items),
            shots=sum(x['shot_count'] for x in results.values()),complete_rest_to_rest_candidates=sum(s['p1_has_preceding_rest'] and s['ends_at_rest'] for d in results.values() for s in d['shots']),
            elapsed_seconds=time.time()-started,frames=run['total_frames']))
        print('YOLO_TRACKING_PILOT_COMPLETE',flush=True)
    except BaseException as exc:
        pipeline.atomic_json(args.output/'status.json',dict(status='failed',error=str(exc),completed=len(results),total=len(items)))
        raise


if __name__=='__main__':
    main()
