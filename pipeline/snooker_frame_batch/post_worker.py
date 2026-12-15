#!/usr/bin/env python3
"""Independent persisted second-stage queue; never reruns game inference."""
import argparse,fcntl,json,os,subprocess,sys,time,traceback,uuid
from pathlib import Path
from store import Store
from status import atomic,publish
from releases import release_for
from video_task import code_hash

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();store=Store(a.root);cfg=store.config
    if code_hash(cfg['postprocess_dir'])!=cfg['postprocess_sha256']:raise ValueError('postprocess release changed')
    with (store.root/'postprocess.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);store.recover_posts();owner=uuid.uuid4().hex
        while True:
            job=store.claim_post(owner);publish(store)
            if job is None:
                snapshot=store.snapshot()
                if not snapshot['paused'] and not snapshot['counts']['pending'] and not snapshot['counts']['running'] and not snapshot['post_counts'].get('pending'):return
                time.sleep(10);continue
            release=release_for(cfg,job);out=store.root/'intermissions'/cfg['postprocess_sha256'][:12]/job['id'];out.mkdir(parents=True,exist_ok=True)
            spec=out/'spec.json';atomic(spec,json.dumps(dict(root=str(store.root),job=job,output=str(out),pipeline_dir=release['pipeline_dir'],reserve_bytes=cfg['min_free_bytes']),ensure_ascii=False))
            try:
                if code_hash(cfg['postprocess_dir'])!=cfg['postprocess_sha256'] or code_hash(release['pipeline_dir'])!=release['pipeline_sha256']:raise ValueError('pinned postprocess/media code changed')
                with (out/'process.log').open('ab') as log:result=subprocess.run([sys.executable,'-B',str(Path(cfg['postprocess_dir'])/'process.py'),'--spec',str(spec)],stdout=log,stderr=subprocess.STDOUT)
                if result.returncode:raise RuntimeError(f'postprocess child exited {result.returncode}; inspect {out}/process.log')
                state=json.loads((out/'run.json').read_text())
                if state.get('status')!='complete':raise RuntimeError('postprocess did not complete')
            except Exception as e:traceback.print_exc();store.finish_post(job['id'],owner,'failed',str(out),str(e))
            else:store.finish_post(job['id'],owner,'complete',str(out))
            publish(store)

if __name__=='__main__':main()
