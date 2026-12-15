"""Independent resident OCR over source-timestamped score crops; no old digit cache."""
import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def recognizer(models, name):
    from rapidocr import RapidOCR, EngineType, ModelType, OCRVersion
    version, size = ((OCRVersion.PPOCRV6, ModelType.TINY) if name == 'v6_tiny'
                     else (OCRVersion.PPOCRV5, ModelType.MOBILE))
    engine = RapidOCR(params={
        'Global.use_det': False, 'Global.use_cls': False, 'Global.use_rec': True,
        'Global.log_level': 'error', 'Global.text_score': 0.,
        'Rec.engine_type': EngineType.ONNXRUNTIME, 'Rec.ocr_version': version,
        'Rec.model_type': size, 'Rec.lang_type': 'en',
        'Rec.model_path': str(Path(models) / (name + '.onnx')), 'Rec.rec_batch_num': 1,
        'EngineConfig.onnxruntime.intra_op_num_threads': 1,
        'EngineConfig.onnxruntime.inter_op_num_threads': 1,
        'EngineConfig.onnxruntime.use_cuda': False})
    engine._load_rec_model()
    return engine


def panels(image):
    h, w = image.shape[:2]
    if not 54 <= h <= 162 or w != 1920:
        raise ValueError(f'Expected original scoreboard crop starting at y=918, got {w}x{h}')
    result = []
    for rect in ((.419,.86018,.461,.9), (.535,.86018,.579,.9)):
        x0,y0,x1,y1 = [round(v*n) for v,n in zip(rect,[w,1080,w,1080])]
        panel = image[y0-918:y1-918,x0:x1]
        ph,pw = panel.shape[:2]
        result.append(panel[round(.12*ph):round(.88*ph),round(.15*pw):round(.85*pw)])
    return result


def arrow(image):
    import numpy as np
    a = image.astype(float)
    def fraction(x0,x1,y0=.866,y1=.894):
        c = a[round(y0*1080)-918:round(y1*1080)-918,round(x0*1920):round(x1*1920)]
        return float(((c[...,2]>120)&(c[...,2]>1.7*c[...,1])&(c[...,2]>1.35*c[...,0])).mean())
    f = [fraction(.405,.417),fraction(.581,.593)]
    side = int(np.argmax(f))
    valid = fraction(.475,.524,.864,.895)>.35 and f[side]>.12 and f[1-side]<.08 and f[side]-f[1-side]>.12
    return side if valid else None


def read_digits(engine, image):
    out = engine.recognize_txt(panels(image))
    raw = [t.strip() for t in out.txts]
    return ([int(t) if re.fullmatch(r'\d{1,3}', t) and int(t)<=200 else None for t in raw],
            [dict(text=t,confidence=float(c)) for t,c in zip(raw,out.scores)])


def stable_groups(rows, minimum=2):
    groups = []
    for row in rows:
        key = (row['frameId'],tuple(row['scores']),row['activeSide'])
        if not groups or groups[-1]['key'] != key or row['originalTimeS']-groups[-1]['rows'][-1]['originalTimeS']>1.5:
            groups.append(dict(key=key, rows=[]))
        groups[-1]['rows'].append(row)
    states = []
    for g in groups:
        rr = g['rows']
        if len(rr)<minimum or any(x is None for x in rr[0]['scores']):
            continue
        states.append(dict(rr[0], stableThroughS=rr[-1]['originalTimeS'], repetitions=len(rr),
                           corroboratingSources=[r['scoreImage'] for r in rr[:2]]))
    return states, groups


def main():
    import cv2
    from PIL import Image, ImageDraw
    p=argparse.ArgumentParser()
    p.add_argument('--source-run',type=Path,required=True)
    p.add_argument('--models',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--frame',type=int,required=True)
    args=p.parse_args(); args.out.mkdir(parents=True,exist_ok=False)
    cv2.setNumThreads(1)
    started=time.perf_counter();engine=recognizer(args.models,'v6_tiny')
    load=time.perf_counter()-started
    rows_path=args.source_run/f'scoreboards/frame{args.frame:02d}/rows.json'
    source=json.loads(rows_path.read_text())
    # The next frame's first seconds are boundary evidence, never a fabricated end marker.
    next_path=args.source_run/f'scoreboards/frame{args.frame+1:02d}/rows.json'
    if next_path.exists(): source+=json.loads(next_path.read_text())[:6]
    rows=[];ts=time.perf_counter()
    for i,row in enumerate(source):
        im=cv2.imread(row['scoreImage'])
        if im is None: raise FileNotFoundError(row['scoreImage'])
        scores,evidence=read_digits(engine,im)
        rows.append(dict(row,oldScores=row['scores'],scores=scores,activeSide=arrow(im),
                         digitEvidence=evidence,sourceMethod='independent_ppocrv6_tiny_cached_source_crop',
                         isLive=None,isReplay=None))
        if i%250==0: print('OCR',i,len(source),flush=True)
    scan=time.perf_counter()-ts;states,groups=stable_groups(rows)
    ts=time.perf_counter();second=recognizer(args.models,'en_v5');second_load=time.perf_counter()-ts
    ts=time.perf_counter();disagreements=[]
    for state in states:
        scores,evidence=read_digits(second,cv2.imread(state['scoreImage']))
        state['crosscheck']=dict(model='en_v5',scores=scores,evidence=evidence,agrees=scores==state['scores'])
        if scores!=state['scores']:disagreements.append(state)
    check=time.perf_counter()-ts
    transitions=[];previous=None
    for state in states:
        if previous is None or state['frameId']!=previous['frameId'] or state['scores']!=previous['scores']:
            transitions.append(state)
        previous=state
    for start in range(0,len(transitions),18):
        part=transitions[start:start+18]
        sheet=Image.new('RGB',(1200,100*len(part)),'white');draw=ImageDraw.Draw(sheet)
        for j,s in enumerate(part):
            im=Image.open(s['scoreImage']).crop((360,0,1560,78))
            sheet.paste(im,(0,j*100+20))
            draw.text((5,j*100+2),f"t={s['originalTimeS']:.0f} frame={s['frameId']} score={s['scores']} active={s['activeSide']} v5={s['crosscheck']['scores']}",fill='black')
        sheet.save(args.out/f'score_states_{start//18:02d}.jpg',quality=98)
    save(args.out/'rows.json',rows);save(args.out/'states.json',states)
    save(args.out/'transitions.json',transitions)
    save(args.out/'disagreements.json',disagreements)
    save(args.out/'summary.json',dict(frame=args.frame,rows=len(rows),stableStates=len(states),
        scoreTransitions=len(transitions),crosscheckDisagreements=len(disagreements),
        invalidRows=sum(any(v is None for v in r['scores']) for r in rows),
        unknownArrowRows=sum(r['activeSide'] is None for r in rows),
        timings=dict(loadV6S=load,readAndOcrS=scan,loadV5S=second_load,crosscheckS=check,totalS=time.perf_counter()-started),
        timingScope='Existing source crops. Does not include original video decoding or previous scene processing.',
        sourceRowsSHA256=hashlib.sha256(rows_path.read_bytes()).hexdigest(),
        models={n:hashlib.sha256((args.models/(n+'.onnx')).read_bytes()).hexdigest() for n in ['v6_tiny','en_v5']},
        oldDigitCacheUsed=False,oldLiveSceneLabelsUsed=False,
        verifiedForTracking=False,reason='Await source visual and visit-boundary audit'))
    print(json.dumps(json.loads((args.out/'summary.json').read_text())),flush=True)


if __name__=='__main__':main()
