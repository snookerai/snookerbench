"""Run the qualifying pipeline on an immutable snapshot of segmented games.

All outputs are candidates for review, never automatic training ground truth.
The input manifest and clips are read-only; friendly output names mirror inputs.
"""
import argparse,csv,fcntl,hashlib,io,json,os,re,sys,time
from pathlib import Path
from batch_run import save,prepare,run_queue,gpu_slots,gpu_token,stages


def inventory(input_root, manifest_text, model, models, include='', limit=0):
    jobs=[];seen=set()
    for row in csv.DictReader(io.StringIO(manifest_text)):
        if not re.search(r'\bQualifying\b',row['title'],re.I):continue
        if include and include.lower() not in (row['match_name']+'/'+row['segment_id']).lower():continue
        name=row['match_name'];segment=row['segment_id']
        if Path(name).name!=name or not re.fullmatch(r'frame-\d{4}(?:-[a-z])?',segment):
            raise ValueError('Unsafe match/segment name')
        match=input_root/name;clip=(match/row['relative_clip_path']).resolve()
        if not clip.is_relative_to(match.resolve()) or not clip.is_file():raise ValueError(f'Missing/unsafe input {clip}')
        receipt=match/'provenance/receipts'/f'{segment}.json'
        r=json.loads(receipt.read_text())
        if int(r['frame_number'])!=int(row['frame_number']):raise ValueError(f'Frame mismatch {receipt}')
        jid=hashlib.sha256(name.encode()).hexdigest()[:16]+'-'+segment
        if jid in seen:raise ValueError(f'Duplicate clip {jid}')
        seen.add(jid)
        cfg=dict(source=str(clip),source_sha256=r.get('clip_sha256'),ball_model=str(model),
            frame=int(row['frame_number']),clip_duration_s=float(row['duration_seconds']),
            actual_source_start_s=float(r['actual_start_seconds']),output_video_first_pts=float(r['output_video_first_pts']),
            long_video=row['source'],long_video_sha256=row['source_sha256'],match_title=row['title'],
            match_name=name,segment_id=segment,collection_id=jid,minimum_break=50,receipt=str(receipt),
            receipt_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest(),ocr_model_identity=models)
        jobs.append(dict(id=jid,title=row['title']+' / '+segment,config=cfg,config_source=str(receipt)))
    jobs.sort(key=lambda j:(j['config']['match_name'],j['config']['segment_id']))
    return jobs[:limit] if limit else jobs


def collection_stages(batch_size, ocr_python, models):
    def stage(name,script,args,outputs,exclusive,resource='cpu',**extra):
        return dict(name=name,script=script,args=args,outputs=outputs,exclusive=exclusive,resource=resource,**extra)
    pipeline=[stage('scan','collection_scan.py',['--base','.'],
                    ['source_scan/summary.json','source_scan/camera_calibration.json'],['source_scan']),
        stage('ocr','collection_ocr.py',['--base','.','--models',str(models)],
              ['ocr/summary.json','ocr/states.json','ocr/rows.json'],['ocr'],python=ocr_python),
        stage('prepare_visits','collection_prepare.py',['--base','.'],['prepared_visits.json'],['prepared_visits.json'])]
    for s in stages(batch_size):
        outputs=['stages/'+s['name']+'.json']
        pipeline.append(stage(s['name'],'collection_stage.py',['--base','.','--stage',s['name'],'--batch-size',str(batch_size)],
                              outputs,outputs,s['resource']))
    return pipeline


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--ball-model',type=Path,required=True);p.add_argument('--ocr-models',type=Path,required=True)
    p.add_argument('--python',required=True);p.add_argument('--ocr-python',required=True)
    p.add_argument('--gpus',default='0,1,2,3');p.add_argument('--jobs-per-gpu',type=int,default=2)
    p.add_argument('--cpu-workers',type=int,default=4);p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--include',default='');p.add_argument('--limit',type=int,default=0)
    p.add_argument('--priority-match',default='',help='Process this match first without excluding other inputs')
    p.add_argument('--resume',action='store_true');p.add_argument('--dry-run',action='store_true')
    p.add_argument('--retries',type=int,default=0);p.add_argument('--stage-timeout',type=float,default=14400)
    a=p.parse_args();root=a.output.resolve();input_root=a.input.resolve()
    if root==input_root or not root.is_relative_to(input_root):p.error('Output must be a NEW child of input output folder')
    if min(a.batch_size,a.cpu_workers)<1 or a.limit<0 or a.retries<0 or a.stage_timeout<0:p.error('Invalid positive capacities')
    slots=gpu_slots(a.gpus,a.jobs_per_gpu)
    for gpu in slots:gpu_token(gpu,os.environ)
    for path in (a.python,a.ocr_python,a.ball_model):
        if not Path(path).is_file():raise FileNotFoundError(path)
    models={name:dict(path=str((a.ocr_models/name).resolve()),sha256=hashlib.sha256((a.ocr_models/name).read_bytes()).hexdigest())
            for name in ('v6_tiny.onnx','en_v5.onnx')}
    snapshot=root/'input_manifest.csv'
    manifest_text=(snapshot if a.resume else input_root/'dataset_manifest.csv').read_text()
    jobs=inventory(input_root,manifest_text,a.ball_model.resolve(),models,a.include,a.limit)
    if a.priority_match:
        jobs.sort(key=lambda j:a.priority_match.lower() not in j['config']['match_name'].lower())
    if not jobs:raise ValueError('No qualifying clips selected')
    pipeline=collection_stages(a.batch_size,a.ocr_python,a.ocr_models.resolve())
    details=dict(clips=len(jobs),matches=len({j['config']['match_name'] for j in jobs}),
        hours=sum(j['config']['clip_duration_s'] for j in jobs)/3600,gpu_slots=slots,cpu_workers=a.cpu_workers,
        batch_size=a.batch_size,output=str(root),human_reviewed=False,training_eligible=False)
    print(json.dumps(details,ensure_ascii=False),flush=True)
    if a.dry_run:return 0
    root.mkdir(parents=True,exist_ok=True);work=root/'_work';work.mkdir(exist_ok=True)
    with (work/'.batch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        states=prepare(work,jobs,pipeline,a.batch_size,a.resume)
        for s in states.values():
            for record in s['stages'].values():record.pop('_session_retries',None)
        snapshot.write_text(manifest_text)
        save(root/'inventory.json',dict(**details,jobs=jobs))
        save(root/'run_config.json',dict(arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
            pipeline=pipeline,pid=os.getpid(),started_at=time.time()))
        for j in jobs:
            c=j['config'];folder=root/c['match_name'];folder.mkdir(exist_ok=True)
            link=folder/c['segment_id'];target=Path('../_work')/j['id']
            if link.is_symlink():
                if os.readlink(link)!=str(target):raise ValueError(f'Unexpected existing link {link}')
            elif link.exists():raise ValueError(f'Unexpected existing output {link}')
            else:link.symlink_to(target,target_is_directory=True)
        return run_queue(work,jobs,pipeline,states,slots,a.cpu_workers,a.python,a.retries,a.stage_timeout,prefer_started=True)

if __name__=='__main__':
    try:raise SystemExit(main())
    except (ValueError,KeyError,OSError) as exc:
        print(f'COLLECTION ERROR: {exc}',file=sys.stderr);raise SystemExit(2)
