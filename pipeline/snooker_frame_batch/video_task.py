#!/usr/bin/env python3
"""A fresh interpreter per release/job prevents stale module imports on resume."""
import argparse,hashlib,json,sys,traceback
from pathlib import Path
from recovery import quarantine_unreceipted

def code_hash(directory):
    h=hashlib.sha256()
    for p in sorted(Path(directory).iterdir()):
        if p.is_file() and p.suffix in ('.py','.json'):h.update(p.name.encode());h.update(p.read_bytes())
    return h.hexdigest()

def execute(spec):
    if code_hash(spec['pipeline_dir'])!=spec['pipeline_sha256']:raise ValueError('pinned pipeline changed')
    quarantine_unreceipted(spec['output'])
    sys.path.insert(0,spec['pipeline_dir'])
    from pipeline import process_video
    return process_video(spec['source'],spec['output'],spec['options'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--spec',required=True);p.add_argument('--result',required=True);a=p.parse_args();status=0
    try:r=dict(ok=True,result=execute(json.loads(Path(a.spec).read_text())))
    except Exception as e:traceback.print_exc();r=dict(ok=False,error=str(e));status=1
    result=Path(a.result);temp=result.with_suffix('.tmp');temp.write_text(json.dumps(r,ensure_ascii=False));temp.replace(result);raise SystemExit(status)
