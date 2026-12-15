"""Multi-GPU, multi-process-per-GPU scheduler for audited qualifying visits.

Standard library only: --dry-run works without importing any inference package.
GPU IDs are logical IDs in the parent's CUDA_VISIBLE_DEVICES namespace.
"""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from batch_checks import check_config, normalized_windows, number

SCRIPTS = Path(__file__).resolve().parent


def save(path, obj):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def gpu_slots(gpus, per_gpu, overrides=''):
    ids = [int(x) for x in gpus.split(',')]
    if not ids or len(ids) != len(set(ids)) or min(ids) < 0 or per_gpu < 1:
        raise ValueError('GPU IDs must be unique nonnegative integers; concurrency must be positive')
    slots = {i: per_gpu for i in ids}
    for item in filter(None, overrides.split(',')):
        gpu, capacity = map(int, item.split(':'))
        if gpu not in slots or capacity < 1:
            raise ValueError('GPU slot overrides must refer to selected GPUs and be positive')
        slots[gpu] = capacity
    return slots


def gpu_token(gpu, environ):
    visible = environ.get('CUDA_VISIBLE_DEVICES')
    if visible is None:
        return str(gpu)
    tokens = [s.strip() for s in visible.split(',') if s.strip()]
    if gpu >= len(tokens) or tokens[gpu] == '-1':
        raise ValueError(f'GPU {gpu} is not visible in CUDA_VISIBLE_DEVICES={visible!r}')
    return tokens[gpu]


def stages(batch_size):
    # outputs: completion witnesses; exclusive: safe to archive on failed retry.
    def stage(name, script, args, outputs, exclusive=(), resource='cpu'):
        return dict(name=name, script=script, args=args, outputs=list(outputs),
                    exclusive=list(exclusive), resource=resource)
    return [
        stage('scout', 'detect.py', ['--config', 'config.json', '--out', 'scout', '--stride', '5',
              '--imgsz', '1280', '--batch', str(batch_size), '--device', '0'],
              ['scout/summary.json', 'scout/detections.jsonl'], ['scout'], 'gpu'),
        stage('discover', 'discover.py', ['--base', '.'],
              ['shots_scout.json', 'fine_config.json', 'motion_audit.json'],
              ['shots_scout.json', 'fine_config.json', 'motion_audit.json']),
        stage('fine', 'detect.py', ['--config', 'fine_config.json', '--out', 'fine', '--stride', '1',
              '--imgsz', '1600', '--field', '0', '--batch', str(batch_size), '--device', '0'],
              ['fine/summary.json', 'fine/detections.jsonl'], ['fine'], 'gpu'),
        stage('assemble', 'assemble.py', ['--base', '.', '--detections', 'fine', '--output', 'delivery_fields'],
              ['delivery_fields/shots.json', 'delivery_fields/summary.json'], ['delivery_fields']),
        stage('labels', 'prepare_candidate_export.py', ['--base', '.'], ['delivery_fields/shots.json']),
        stage('clean', 'clean_frames.py', ['--base', '.', '--delivery', 'delivery_fields'],
              ['delivery_fields/clean_pre_audit.json']),
        stage('recover_pixels', 'recover_pixels.py', ['--base', '.', '--input', 'fine'],
              ['recovered_v2/detections.jsonl', 'recovered_v2/recovery_audit.json'], ['recovered_v2']),
        stage('routes', 'export_routes.py', ['--base', '.', '--shots', 'delivery_fields', '--output', 'routes'],
              ['routes/routes.json', 'routes/source_config.json'], ['routes']),
        stage('timebase', 'audit_timebase.py', ['--base', '.', '--routes', 'routes'], ['routes/routes.json']),
        stage('events', 'batch_events.py', ['--base', '.'],
              ['events/validation.json', 'events/summary.json', 'events/visit/routes.json',
               'events/batch_quality.json'], ['events', 'event_cache.json.gz', 'event_manifest.json']),
    ]


def load_jobs(manifest):
    payload = json.loads(manifest.read_text())
    entries = payload.get('jobs') if isinstance(payload, dict) else payload
    if not isinstance(entries, list) or not entries:
        raise ValueError('Manifest must contain a nonempty jobs list')
    jobs, seen = [], set()
    for entry in entries:
        jid = entry['id']
        if not isinstance(jid, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,95}', jid) or jid in seen:
            raise ValueError(f'Unsafe or duplicate job ID: {jid!r}')
        seen.add(jid)
        path = Path(entry['config'])
        path = (manifest.parent / path).resolve() if not path.is_absolute() else path.resolve()
        config = json.loads(path.read_text())
        for key in ('source', 'ball_model'):
            p = Path(config[key])
            config[key] = str((path.parent / p).resolve() if not p.is_absolute() else p.resolve())
        check_config(config)
        config['windows'] = normalized_windows(config['windows'])
        # discover/assemble currently operate on ONE contiguous audited visit.
        if len(config['windows']) != 1:
            raise ValueError(f'{jid}: split disjoint visits into separate jobs')
        for key in ('visit_id', 'player', 'frame'):
            if config.get(key) is None:
                raise ValueError(f'{jid}: missing {key}')
        events = config.get('score_events', [])
        if not events:
            raise ValueError(f'{jid}: no audited score events')
        previous = -1
        lo, hi = config['windows'][0]
        for e in events:
            t = e.get('score_time_s'); before = e.get('previous_score_time_s')
            if (not number(t) or not number(before) or not lo <= t <= hi or not before < t
                    or t <= previous or e.get('points') not in range(1, 8)
                    or 'score_after' not in e or 'scoring_colour' not in e):
                raise ValueError(f'{jid}: invalid or unordered score event {e!r}')
            previous = t
        proof = entry.get('frame_end_evidence', config.get('frame_end_evidence'))
        if proof is not None:
            config['frame_end_evidence'] = proof
        jobs.append(dict(id=jid, title=entry.get('title', jid), config=config, config_source=str(path)))
    return jobs


def signature(job, batch_size):
    files = {}
    for key in ('source', 'ball_model'):
        p = Path(job['config'][key]); st = p.stat()
        files[key] = dict(path=str(p), size=st.st_size, mtime_ns=st.st_mtime_ns)
    code = hashlib.sha256()
    for p in sorted(SCRIPTS.glob('*.py')):
        code.update(p.name.encode()); code.update(p.read_bytes())
    value = dict(config=job['config'], title=job['title'], files=files,
                 code_sha256=code.hexdigest(), batch_size=batch_size)
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def prepare(root, jobs, pipeline, batch_size, resume):
    states = {}
    # Validate every existing state BEFORE writing any new job.
    for job in jobs:
        base = root / job['id']; fingerprint = signature(job, batch_size)
        if base.exists():
            if not resume:
                raise ValueError(f'{base} exists; use --resume or a new output directory')
            state = json.loads((base / 'job_status.json').read_text())
            if state['fingerprint'] != fingerprint:
                raise ValueError(f'{job["id"]}: code/config/input changed; use a new output directory')
            if json.loads((base / 'config.json').read_text()) != job['config']:
                raise ValueError(f'{job["id"]}: frozen job config changed')
            for record in state['stages'].values():
                if record.get('status') == 'running' and record.get('pid'):
                    try:
                        os.kill(record['pid'], 0)
                    except ProcessLookupError:
                        pass
                    else:
                        raise ValueError(f'{job["id"]}: previous worker PID {record["pid"]} is still alive; cannot resume into its outputs')
            for stage in pipeline:
                record = state['stages'].get(stage['name'], {})
                if record.get('status') == 'completed' and any(not (base / p).is_file() for p in stage['outputs']):
                    raise ValueError(f'{job["id"]}/{stage["name"]}: completed output missing; use a new output directory')
            state['status'] = 'queued'
        else:
            state = dict(id=job['id'], fingerprint=fingerprint, status='queued', stages={})
        states[job['id']] = state
    for job in jobs:
        base = root / job['id']; base.mkdir(exist_ok=True)
        (base / 'logs').mkdir(exist_ok=True)
        save(base / 'config.json', job['config'])
        save(base / 'job_status.json', states[job['id']])
    return states


def archive_partial(base, stage, attempt):
    for relative in stage['exclusive']:
        path = base / relative
        if path.exists():
            dest = base / 'partial' / f'{stage["name"]}-{attempt}-{time.time_ns()}' / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            path.rename(dest)


def run_queue(root, jobs, pipeline, states, slots, cpu_workers, python, retries=0,
              timeout=0, poll=.2, stop=None, install_signals=True, prefer_started=False):
    """Dispatch ready stages. CPU and GPU limits are independent, each job sequential."""
    stop = stop if stop is not None else {'requested': False}
    running = {}; old_handlers = {}; cursor = 0; counts = Counter(); stopping_at = None
    def cancel(signum, frame):
        stop['requested'] = True
    if install_signals:
        for sig in (signal.SIGINT, signal.SIGTERM):
            old_handlers[sig] = signal.signal(sig, cancel)
    def persist(jid):
        save(root / jid / 'job_status.json', states[jid])
    def summary():
        save(root / 'batch_status.json', dict(updated_at=time.time(), gpu_slots=slots,
             cpu_workers=cpu_workers, jobs={k:dict(status=s['status'], stage=s.get('current_stage'),
             error=s.get('error')) for k,s in states.items()}, all_completed=all(s['status']=='completed' for s in states.values())))
    try:
        while True:
            changed = False
            if stop['requested'] and stopping_at is None:
                stopping_at = time.monotonic()
                for task in running.values():
                    try: os.killpg(task['proc'].pid, signal.SIGTERM)
                    except ProcessLookupError: pass
                for jid,s in states.items():
                    if s['status'] not in ('completed','failed') and jid not in running:
                        s['status'] = 'cancelled'; persist(jid)
                changed = True
            for jid, task in list(running.items()):
                proc = task['proc']; elapsed = time.monotonic() - task['started']
                if timeout and elapsed > timeout and not task.get('timed_out'):
                    task['timed_out'] = time.monotonic()
                    try: os.killpg(proc.pid, signal.SIGTERM)
                    except ProcessLookupError: pass
                deadline = task.get('timed_out', stopping_at)
                if deadline is not None and time.monotonic()-deadline > 5 and proc.poll() is None:
                    try: os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError: pass
                rc = proc.poll()
                if rc is None: continue
                task['log'].close(); counts[task['resource_key']] -= 1
                s = states[jid]; stage = task['stage']; record = s['stages'][stage['name']]
                missing = [p for p in stage['outputs'] if not (root / jid / p).is_file()]
                ok = rc == 0 and not missing and not task.get('timed_out') and not stop['requested']
                record.update(status='completed' if ok else 'failed', exit_code=rc, elapsed_s=elapsed,
                              missing_outputs=missing, timed_out=bool(task.get('timed_out')))
                s['status'] = 'queued' if ok else 'failed'
                if not ok:
                    s['error'] = f'{stage["name"]}: exit={rc}, missing={missing}, timeout={bool(task.get("timed_out"))}; see {record["log"]}'
                    if stop['requested']: s['status'] = 'cancelled'
                    elif task['retry_count'] < retries: s['status'] = 'queued'
                else:
                    s.pop('error', None)
                persist(jid); del running[jid]; changed = True
                print(json.dumps(dict(job=jid, stage=stage['name'], status=record['status'], gpu=record['gpu'], elapsed_s=round(elapsed,2))), flush=True)
            if not stop['requested']:
                # Rotate the ready queue so long pipelines cannot starve later jobs.
                ready_jobs = [jobs[(cursor+offset) % len(jobs)] for offset in range(len(jobs))]
                if prefer_started:
                    ready_jobs.sort(key=lambda j: -sum(r.get('status') == 'completed' for r in states[j['id']]['stages'].values()))
                for job in ready_jobs:
                    jid = job['id']; s = states[jid]
                    if s['status'] in ('failed','cancelled','completed') or jid in running: continue
                    stage = next((x for x in pipeline if s['stages'].get(x['name'],{}).get('status')!='completed'), None)
                    if stage is None:
                        s.update(status='completed', current_stage=None); persist(jid); changed=True; continue
                    gpu = None; key = 'cpu'
                    if stage['resource'] == 'gpu':
                        available = [g for g,n in slots.items() if counts[g] < n]
                        if not available: continue
                        gpu = min(available, key=lambda g:counts[g]/slots[g]); key=gpu
                    elif counts['cpu'] >= cpu_workers: continue
                    base=root/jid; old=s['stages'].get(stage['name'],{}); attempt=old.get('attempt',0)+1
                    archive_partial(base,stage,attempt)
                    logpath=base/'logs'/f'{stage["name"]}.{attempt}.log'; log=logpath.open('w')
                    env=os.environ.copy(); env.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',PYTHONUNBUFFERED='1')
                    env['CUDA_VISIBLE_DEVICES'] = gpu_token(gpu,env) if gpu is not None else ''
                    command=[stage.get('python',python),str(SCRIPTS/'offline_run.py'),str(SCRIPTS/stage['script']),*stage['args']]
                    record=dict(status='running',attempt=attempt,gpu=gpu,cuda_visible_devices=env['CUDA_VISIBLE_DEVICES'],
                                command=command,log=str(logpath.relative_to(root)),started_at=time.time())
                    s['stages'][stage['name']]=record; s.update(status='running',current_stage=stage['name'])
                    try:
                        proc=subprocess.Popen(command,cwd=base,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    except OSError as exc:
                        log.close(); record.update(status='failed',error=str(exc)); s.update(status='failed',error=str(exc)); persist(jid); changed=True; continue
                    record['pid']=proc.pid
                    running[jid]=dict(proc=proc,log=log,stage=stage,resource_key=key,started=time.monotonic(),retry_count=old.get('_session_retries',-1)+1)
                    record['_session_retries']=running[jid]['retry_count']
                    counts[key]+=1; persist(jid); changed=True
                cursor=(cursor+1)%len(jobs)
            if changed: summary()
            if not running and all(s['status'] in ('failed','cancelled','completed') for s in states.values()): break
            time.sleep(poll)
    finally:
        for task in running.values():
            try: os.killpg(task['proc'].pid, signal.SIGKILL)
            except ProcessLookupError: pass
            task['proc'].wait(); task['log'].close()
        for sig,handler in old_handlers.items(): signal.signal(sig,handler)
        summary()
    return 0 if all(s['status']=='completed' for s in states.values()) else 1


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gpus',default='0'); p.add_argument('--jobs-per-gpu',type=int,default=1)
    p.add_argument('--gpu-slots',default='',help='Overrides, e.g. 0:2,1:3')
    p.add_argument('--cpu-workers',type=int,default=2); p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--python',default=sys.executable,help='Inference Python executable or run-python wrapper')
    p.add_argument('--resume',action='store_true'); p.add_argument('--dry-run',action='store_true')
    p.add_argument('--retries',type=int,default=0); p.add_argument('--stage-timeout',type=float,default=0,help='Seconds, 0 disables')
    a=p.parse_args()
    if os.sep in a.python: a.python=str(Path(a.python).resolve())
    if min(a.cpu_workers,a.batch_size)<1 or a.retries<0 or a.stage_timeout<0: p.error('Invalid concurrency/batch/retry/timeout value')
    slots=gpu_slots(a.gpus,a.jobs_per_gpu,a.gpu_slots)
    for gpu in slots: gpu_token(gpu,os.environ)
    jobs=load_jobs(a.manifest.resolve()); pipeline=stages(a.batch_size); root=a.output.resolve()
    if a.dry_run:
        print(json.dumps(dict(jobs=[dict(id=j['id'],source=j['config']['source'],visit=j['config']['visit_id']) for j in jobs],
              gpu_slots=slots,cpu_workers=a.cpu_workers,stages=pipeline,output=str(root),
              note='Config/file preflight only; GPU capacity and inference dependencies are checked when workers run'),ensure_ascii=False,indent=2)); return 0
    root.mkdir(parents=True,exist_ok=True)
    with (root/'.batch.lock').open('a') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise ValueError('Another scheduler already owns this output directory')
        states=prepare(root,jobs,pipeline,a.batch_size,a.resume)
        for s in states.values():
            for record in s['stages'].values(): record.pop('_session_retries',None)
        save(root/'batch_manifest.json',dict(jobs=jobs,gpu_slots=slots,cpu_workers=a.cpu_workers))
        return run_queue(root,jobs,pipeline,states,slots,a.cpu_workers,a.python,a.retries,a.stage_timeout)


if __name__=='__main__':
    try: raise SystemExit(main())
    except (ValueError,KeyError,OSError) as exc:
        print(f'BATCH ERROR: {exc}',file=sys.stderr); raise SystemExit(2)
