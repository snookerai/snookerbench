#!/usr/bin/env python3
"""Initialize, inspect, and pause the multi-GPU whole-video queue."""
import argparse,hashlib,json,shutil
from pathlib import Path
from gpu import inventory
from status import publish
from store import Store,GIB
from worker import code_hash

def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()

def verified_completions(report):
    if not report:return {}
    report=Path(report).resolve();data=json.loads(report.read_text());result={}
    for item in data['runs']:
        run=(report.parent/item['run']).resolve()
        if not run.is_relative_to(report.parent):raise ValueError('completion outside report root')
        r=json.loads((run/'run.json').read_text());history=json.loads((run/'score_history.json').read_text());exports=json.loads((run/'exports.json').read_text())
        if r['status']!='complete' or not history.get('valid') or len(exports)!=r['frames']:raise ValueError('invalid completion: '+str(run))
        source=Path(r['identity']['source']).resolve();stat=source.stat()
        if (stat.st_size,stat.st_mtime_ns)!=(r['identity']['size'],r['identity']['mtime_ns']):continue
        if r.get('source_sha256')!=item['source_sha256'] or file_hash(source)!=item['source_sha256']:raise ValueError('completion source hash mismatch')
        for e in exports:
            for key in ('clip_path','thumbnail_path'):
                p=Path(e[key]).resolve()
                if not p.is_relative_to(run) or not p.is_file() or p.stat().st_size==0:raise ValueError('missing completed export')
                if file_hash(p)!=e[key.replace('_path','_sha256')]:raise ValueError('completed export hash mismatch')
        result[str(source)]=str(run)
    return result

def prioritized(rows):
    # Start with 3-4h videos, interleaving main-tour and qualifying sources.
    mains=[];quals=[];others=[]
    for r in rows:
        if 3*3600<=r['duration']<=4*3600:
            (quals if 'qualif' in r['source'].lower() else mains).append(r)
        else:others.append(r)
    for group in (mains,quals):group.sort(key=lambda r:abs(r['duration']-3.5*3600))
    first=[]
    for i in range(max(len(mains),len(quals),0)):
        for group in (mains,quals):
            if i<len(group):first.append(group[i])
    return first+sorted(others,key=lambda r:abs(r['duration']-3.5*3600))

def init(a):
    root=Path(a.root).resolve()
    if root.exists():raise FileExistsError('choose a new batch directory')
    data=json.loads(Path(a.inventory).read_text());rows=data if isinstance(data,list) else data['videos']
    rows=prioritized([r for r in rows if r['status']=='eligible'])
    if not rows:raise ValueError('empty eligible inventory')
    devices={r['index']:r for r in inventory()};selected=[devices[int(i)]['uuid'] for i in a.gpus.split(',')]
    if len(set(selected))!=len(selected):raise ValueError('duplicate GPUs')
    completed=verified_completions(a.completed_report)
    root.mkdir(parents=True);code=root/'code';code.mkdir()
    ignore=shutil.ignore_patterns('__pycache__','tests','*.pyc')
    pipeline=code/'snooker_frame_splitter';shutil.copytree(a.pipeline_dir,pipeline,ignore=ignore)
    shutil.copytree(Path(__file__).resolve().parent,code/'snooker_frame_batch',ignore=ignore)
    shutil.copyfile(a.inventory,root/'inventory.json')
    cfg=dict(gpus=selected,lease_dir=str(Path(a.lease_dir).resolve()),pipeline_dir=str(pipeline),pipeline_sha256=code_hash(pipeline),runner_sha256=code_hash(code/'snooker_frame_batch'),
        min_free_bytes=int(a.reserve_gib*GIB),min_gpu_free_mib=a.min_gpu_free_mib,
        options=dict(profile='auto',tesseract=a.tesseract,workers=a.ocr_workers,width=1280,preroll=5,reserve_gib=a.reserve_gib,
            encoder='copy',copy_fallback='h264_nvenc',cpu_decode=False))
    store=Store.create(root,rows,cfg,completed);publish(store)
    print(json.dumps(dict(root=str(root),counts=store.counts(),gpus=selected,pipeline_sha256=cfg['pipeline_sha256']),indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='command',required=True)
    i=s.add_parser('init');i.add_argument('--root',required=True);i.add_argument('--inventory',required=True);i.add_argument('--pipeline-dir',required=True)
    i.add_argument('--completed-report');i.add_argument('--gpus',default='0,1,2,3');i.add_argument('--lease-dir',required=True);i.add_argument('--tesseract',default='tesseract')
    i.add_argument('--ocr-workers',type=int,default=4);i.add_argument('--reserve-gib',type=float,default=100);i.add_argument('--min-gpu-free-mib',type=int,default=3072)
    for name in ('status','pause','resume'):
        q=s.add_parser(name);q.add_argument('--root',required=True)
    a=p.parse_args()
    if a.command=='init':
        if not 1<=a.ocr_workers<=8 or a.reserve_gib<20 or a.min_gpu_free_mib<1024:p.error('invalid resource limits')
        init(a);return
    store=Store(a.root)
    if a.command in ('pause','resume'):store.pause(a.command=='pause')
    data=publish(store);print(json.dumps({k:data[k] for k in ('updated_at','paused','counts','workers')},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
