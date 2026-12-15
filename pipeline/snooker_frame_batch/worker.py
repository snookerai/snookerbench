#!/usr/bin/env python3
"""One persistent whole-video worker per leased physical GPU."""
import argparse,contextlib,hashlib,json,os,shutil,subprocess,sys,threading,time,traceback,uuid
from pathlib import Path
from gpu import gpu_lease,inventory,ordinal_for
from store import Store
from status import publish,atomic
from releases import release_for,retry_job

def code_hash(directory):
    h=hashlib.sha256()
    for p in sorted(Path(directory).iterdir()):
        if p.is_file() and p.suffix in ('.py','.json'):h.update(p.name.encode());h.update(p.read_bytes())
    return h.hexdigest()

def run(root,gpu):
    store=Store(root);cfg=store.config
    if code_hash(Path(__file__).resolve().parent)!=cfg['runner_sha256']:raise ValueError('frozen runner changed')
    if gpu not in cfg['gpus']:raise ValueError('GPU is not in this queue configuration')
    # Acquire before recovery: no previous worker on this device may still run.
    with gpu_lease(cfg['lease_dir'],gpu):
        os.environ['CUDA_VISIBLE_DEVICES']=gpu
        ordinal=ordinal_for(gpu)
        owner=uuid.uuid4().hex;store.register(gpu,owner,os.getpid());stop=threading.Event()
        state={'status':'starting','message':f'CUDA ordinal {ordinal}'};state_lock=threading.Lock()
        def update(status,message=''):
            with state_lock:state.update(status=status,message=message)
            store.worker_state(gpu,owner,status,message)
        def heartbeat():
            while not stop.wait(10):
                try:
                    with state_lock:s=dict(state)
                    store.worker_state(gpu,owner,s['status'],s['message']);publish(store)
                except Exception:traceback.print_exc()
        thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
        print(json.dumps(dict(event='device_binding',gpu_uuid=gpu,cuda_ordinal=ordinal,pid=os.getpid())),flush=True)
        try:
            while True:
                devices={r['uuid']:r for r in inventory()};device=devices.get(gpu)
                if device is None:raise RuntimeError('physical GPU disappeared')
                if device['free_mib']<cfg['min_gpu_free_mib'] or device['encoder']>10 or device['decoder']>10:
                    update('waiting_gpu',f"free {device['free_mib']} MiB; enc {device['encoder']}%; dec {device['decoder']}%");time.sleep(10);continue
                job,reason=store.claim(gpu,owner,shutil.disk_usage(store.root).free)
                if job is None:
                    update('finished' if reason=='empty' else reason);publish(store)
                    if reason=='empty':break
                    time.sleep(10);continue
                update('running',job['title']);publish(store)
                directory=Path(job['output_dir']);directory.mkdir(parents=True,exist_ok=True)
                release=release_for(cfg,job)
                logs=store.root/'logs';logs.mkdir(exist_ok=True)
                options=dict(release['options'],resume=(directory/'run.json').exists(),gpu_index=ordinal)
                with (logs/(job['id']+'.log')).open('a',buffering=1) as log:
                    with contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                        print(json.dumps(dict(event='start',job=job['id'],gpu_uuid=gpu,cuda_ordinal=ordinal,attempt=job['attempts'])),flush=True)
                        try:
                            if code_hash(release['pipeline_dir'])!=release['pipeline_sha256']:raise ValueError('frozen pipeline changed')
                            spec=logs/(job['id']+f'.attempt-{job["attempts"]}.json');result_path=spec.with_suffix('.result.json')
                            atomic(spec,json.dumps(dict(source=job['source'],output=str(directory),pipeline_dir=release['pipeline_dir'],pipeline_sha256=release['pipeline_sha256'],options=options),ensure_ascii=False))
                            process=subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('video_task.py')),'--spec',str(spec),'--result',str(result_path)],stdout=log,stderr=subprocess.STDOUT)
                            result=json.loads(result_path.read_text()) if result_path.exists() else {}
                            if process.returncode or not result.get('ok') or result.get('result',{}).get('status')!='complete':raise RuntimeError(result.get('error') or f'video child exited {process.returncode}')
                        except Exception as e:
                            traceback.print_exc();store.finish(job['id'],owner,'failed',str(e))
                            if job.get('release_id')=='legacy' and cfg.get('default_release') not in (None,'legacy'):
                                with store.db() as c:failed=dict(c.execute('SELECT * FROM jobs WHERE id=?',(job['id'],)).fetchone())
                                retry_job(store,failed,cfg['default_release'])
                        else:store.finish(job['id'],owner,'complete')
                publish(store)
        finally:
            stop.set();thread.join(timeout=15);publish(store)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--gpu',required=True);a=p.parse_args();run(a.root,a.gpu)
