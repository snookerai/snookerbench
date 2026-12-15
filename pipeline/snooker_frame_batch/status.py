"""Atomic read-only status; contains no credentials or write endpoints."""
import json,os,tempfile
from pathlib import Path

def atomic(path,text):
    path=Path(path);fd,name=tempfile.mkstemp(prefix='.'+path.name,dir=path.parent)
    try:
        with os.fdopen(fd,'w') as f:f.write(text);f.flush();os.fsync(f.fileno())
        os.replace(name,path)
    finally:
        if os.path.exists(name):os.unlink(name)

def publish(store):
    data=store.snapshot()
    summaries=[j.get('post_progress',{}) for j in data['jobs'] if j.get('post_status')=='complete']
    data['result_totals']={k:sum(x.get(k) or 0 for x in summaries) for k in ('games','separated','needs_review','intermission_seconds','score_observations')}
    published=[]
    for j in data['jobs']:
        if j['status']=='complete':published.append(str((Path(j['output_dir']) if j.get('output_dir') else store.root/'runs'/j['id']).relative_to(store.root)))
    atomic(store.root/'published.json',json.dumps(published,ensure_ascii=False))
    atomic(store.root/'batch_status.json',json.dumps(data,ensure_ascii=False,indent=2))
    return data
