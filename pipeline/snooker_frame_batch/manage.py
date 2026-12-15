#!/usr/bin/env python3
"""Explicit stop/prepare/resume for a durable batch; prepare never starts jobs."""
import argparse,fcntl,json,os,re,shutil,sqlite3,subprocess
from contextlib import ExitStack
from datetime import datetime,timezone
from pathlib import Path
from store import Store,now
from status import atomic,publish
from gpu import gpu_lease,inventory
from releases import prepare_upgrade
from video_task import code_hash

def systemctl(*args):return subprocess.run(['systemctl','--user',*args],check=True,capture_output=True,text=True).stdout

def units(config,prefix=None):
    if config.get('service_units'):return config['service_units']
    prefix=prefix or 'snooker-frame-batch'
    return dict(gpus=[f'{prefix}-gpu{i}.service' for i in range(len(config['gpus']))],post='snooker-frame-intermission.service')

def names(mapping):
    result=[*mapping['gpus'],mapping['post']]
    if not all(re.fullmatch(r'snooker[-\w]*\.service',x) for x in result):raise ValueError('refusing services outside the snooker namespace')
    return result

def present(name):
    p=subprocess.run(['systemctl','--user','show',name,'-p','LoadState','--value'],capture_output=True,text=True)
    return p.stdout.strip() not in ('','not-found')

def stopped(mapping):
    for name in names(mapping):
        if not present(name):continue
        if systemctl('show',name,'-p','ActiveState','--value').strip() not in ('inactive','failed'):raise ValueError('stop service first: '+name)

def backup(store,tag):
    directory=store.root/'backups'/(tag+'-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'));directory.mkdir(parents=True)
    for name in ('queue.sqlite','manual.sqlite'):
        if not (store.root/name).exists():continue
        with sqlite3.connect(store.root/name) as source,sqlite3.connect(directory/name) as target:source.backup(target)
    shutil.copy2(store.root/'config.json',directory/'config.json');return directory

def checkpoint(store):
    cfg=store.config
    with ExitStack() as locks:
        for gpu in cfg['gpus']:locks.enter_context(gpu_lease(cfg['lease_dir'],gpu))
        for name in ('postprocess.lock','manual_export.lock'):
            lock=locks.enter_context((store.root/name).open('a'));fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        directory=backup(store,'checkpoint')
        with store.db() as c:
            c.execute('BEGIN IMMEDIATE');active=[dict(j) for j in c.execute("SELECT * FROM jobs WHERE status='running' OR post_status='running'")]
            for job in active:store.event(c,'stopped_checkpoint',job['id'],dict(output=job.get('output_dir'),release=job.get('release_id'),owner=job.get('owner'),post_status=job.get('post_status')))
            c.execute("UPDATE jobs SET status='pending',owner=NULL,gpu_uuid=NULL,reserved_bytes=0,error='interrupted: checkpoint retained' WHERE status='running'")
            c.execute("UPDATE jobs SET post_status='pending',post_owner=NULL,post_reserved_bytes=0 WHERE post_status='running'")
            c.execute("UPDATE workers SET status='stopped',pid=0,message='checkpoint saved; manual resume required',updated_at=?",(now(),))
            c.execute("UPDATE meta SET value='true' WHERE key='paused'")
            c.execute("DELETE FROM disk_reservations WHERE substr(id,1,7)='manual:'")
        manual=store.root/'manual.sqlite'
        if manual.exists():
            with sqlite3.connect(manual) as c:c.execute("UPDATE exports SET status='queued',updated_at=? WHERE status='running'",(now(),))
        atomic(directory/'checkpoint.json',json.dumps(dict(created_at=now(),active=active,counts=store.counts()),ensure_ascii=False,indent=2));publish(store)
        return str(directory)

def render_units(config):
    mapping=units(config);runtime=config['runtime_path'];runner=config['runner_dir'];root=config['batch_root'];work=Path(root).parent.parent
    header='[Unit]\nAfter=network.target\n[Service]\nType=simple\n'
    common='\nRestart=on-failure\nRestartSec=20\nKillMode=control-group\nTimeoutStopSec=30\nNice=10\nIOSchedulingClass=best-effort\nIOSchedulingPriority=7\n[Install]\nWantedBy=default.target\n'
    result={}
    for gpu,name in zip(config['gpus'],mapping['gpus']):result[name]=header+f'WorkingDirectory={work}\nExecStart={runtime} {runner}/worker.py --root {root} --gpu {gpu}'+common
    result[mapping['post']]=header+f'WorkingDirectory={work}\nExecStart={runtime} {runner}/post_worker.py --root {root}'+common
    return result

def install(config):
    destination=Path.home()/'.config/systemd/user';destination.mkdir(parents=True,exist_ok=True)
    for name,text in render_units(config).items():atomic(destination/name,text)
    systemctl('daemon-reload')
    # Intentionally do not enable/start anything. Reboot must remain idle.
    for name in names(units(config)):
        if present(name):systemctl('disable',name)

def resume(store):
    cfg=store.config;mapping=units(cfg)
    requested=names(mapping)
    if not store.counts()['pending'] and not store.counts()['running']:requested=[n for n in requested if n not in mapping['gpus']]
    active=[name for name in requested if present(name) and systemctl('show',name,'-p','ActiveState','--value').strip()=='active']
    if len(active)==len(requested) and not store.snapshot()['paused']:return dict(already_running=True,active=active,counts=store.counts(),paused=False)
    if code_hash(cfg['runner_dir'])!=cfg['runner_sha256'] or code_hash(cfg['postprocess_dir'])!=cfg['postprocess_sha256']:raise ValueError('pinned control/postprocess release changed')
    for release in cfg['releases'].values():
        if code_hash(release['pipeline_dir'])!=release['pipeline_sha256']:raise ValueError('pinned pipeline release changed')
    available={g['uuid'] for g in inventory()}
    if not set(cfg['gpus']).issubset(available):raise ValueError('configured physical GPUs missing after reboot')
    if not Path(cfg['runtime_path']).is_file() or not store.root.exists():raise ValueError('dataset/runtime unavailable')
    store.pause(True);started=[]
    try:
        for name in requested:
            if name not in active:systemctl('start',name);started.append(name)
        for name in requested:
            if systemctl('show',name,'-p','ActiveState','--value').strip()!='active':raise RuntimeError('service did not become active: '+name)
        store.pause(False)
    except BaseException:
        store.pause(True)
        for name in started:
            try:systemctl('stop',name)
            except Exception:pass
        raise
    publish(store);return dict(started=started,counts=store.counts(),auto_start_enabled=False)

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    for command in ('stop','resume','status'):
        q=sub.add_parser(command);q.add_argument('--root',required=True)
    q=sub.add_parser('prepare');q.add_argument('--root',required=True);q.add_argument('--pipeline-dir',required=True);q.add_argument('--post-dir',required=True);q.add_argument('--runtime',required=True);q.add_argument('--release',default='v2');q.add_argument('--unit-prefix',default='snooker-frame-batch');q.add_argument('--promote-unstarted',action='store_true')
    a=p.parse_args();store=Store(a.root)
    if a.command=='stop':
        store.pause(True);mapping=units(store.config);existing=[x for x in names(mapping) if present(x)]
        if existing:systemctl('disable','--now',*existing)
        stopped(mapping);print(json.dumps(dict(checkpoint=checkpoint(store),counts=store.counts()),ensure_ascii=False,indent=2))
    elif a.command=='prepare':
        mapping=units(store.config,a.unit_prefix);stopped(mapping);backup(store,'before-upgrade')
        result=prepare_upgrade(store,a.pipeline_dir,Path(__file__).resolve().parent,a.post_dir,a.release,promote_unstarted=a.promote_unstarted)
        store.config.update(batch_root=str(store.root),runtime_path=str(Path(a.runtime).resolve()),service_units=mapping)
        atomic(store.root/'config.json',json.dumps(store.config,ensure_ascii=False,indent=2));install(store.config);publish(store)
        for command in ('stop','resume','status'):
            path=store.root/(command+'.sh');atomic(path,'#!/bin/bash\nset -euo pipefail\nexec '+store.config['runtime_path']+' '+store.config['runner_dir']+'/manage.py '+command+' --root '+str(store.root)+'\n');path.chmod(0o750)
        print(json.dumps(dict(result,paused=True,services_started=False),ensure_ascii=False,indent=2))
    elif a.command=='resume':print(json.dumps(resume(store),ensure_ascii=False,indent=2))
    else:
        data=publish(store);print(json.dumps({k:data[k] for k in ('paused','counts','post_counts','workers')},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
