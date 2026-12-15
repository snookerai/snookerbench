#!/usr/bin/env python3
"""Install one run's explicit resume/stop/status commands; never start at install."""
import argparse,json,re,shlex,subprocess
from pathlib import Path
from batch import load_run


def quoted(value):
    value=str(value)
    if any(c in value for c in '\n\r\x00$'):raise ValueError('unsupported systemd path')
    return '"'+value.replace('\\','\\\\').replace('"','\\"').replace('%','%%')+'"'


def render(run,runtime,prefix,gpus,pythonpath,web):
    run,cfg,_,_=load_run(run)
    if not re.fullmatch(r'snooker-[a-z0-9-]+',prefix):raise ValueError('invalid snooker service prefix')
    if len(gpus)!=cfg['shards'] or len(set(gpus))!=len(gpus) or any(g<0 for g in gpus):raise ValueError('one unique GPU per analysis shard required')
    common='Restart=on-failure\nRestartSec=15\nKillMode=control-group\nTimeoutStopSec=30\nNice=10\nIOSchedulingClass=best-effort\nIOSchedulingPriority=7\n'
    env=''.join('Environment='+quoted(x)+'\n' for x in ['PYTHONPATH='+pythonpath,'HF_HUB_OFFLINE=1','TRANSFORMERS_OFFLINE=1','OMP_NUM_THREADS=2'])
    units={}
    for kind in ('analysis','export'):
        for shard,gpu in enumerate(gpus):
            name=f'{prefix}-{kind}{shard}.service';log=run/f'{kind}{shard}.log'
            cmd=[runtime,'-u',run/'code/batch.py','analyze' if kind=='analysis' else 'export','--run',run,'--gpu',gpu]
            if kind=='analysis':cmd+=['--shard',shard]
            units[name]='[Unit]\nDescription=Snooker final pause '+kind+'\nStartLimitIntervalSec=60\nStartLimitBurst=3\n[Service]\nType=exec\n'+env+'ExecStart='+' '.join(map(quoted,cmd))+'\n'+common+'StandardOutput=append:'+str(log)+'\nStandardError=append:'+str(log)+'\n'
    name=prefix+'-finish.service';cmd=[runtime,'-u',run/'code/finish.py','--run',run]
    if web:cmd+=['--web',web]
    units[name]='[Unit]\nDescription=Snooker one-time final verification\n[Service]\nType=exec\nExecStart='+' '.join(map(quoted,cmd))+'\nKillMode=control-group\nTimeoutStopSec=30\nNice=10\nStandardOutput=append:'+str(run/'finish.log')+'\nStandardError=append:'+str(run/'finish.log')+'\n'
    return units


def install(run,runtime,prefix,gpus,pythonpath,web):
    run=Path(run).resolve();runtime=Path(runtime).resolve(strict=True)
    units=render(run,runtime,prefix,gpus,pythonpath,web)
    target=Path.home()/'.config/systemd/user';target.mkdir(parents=True,exist_ok=True)
    for name,text in units.items():
        path=target/name
        if path.exists() and path.read_text()!=text:raise FileExistsError('service already has different configuration: '+name)
    for name,text in units.items():(target/name).write_text(text)
    subprocess.run(['systemctl','--user','daemon-reload'],check=True)
    names=' '.join(map(shlex.quote,units))
    scripts={'resume':f'systemctl --user reset-failed {names} 2>/dev/null || true\nsystemctl --user start {names}',
             'stop':f'systemctl --user stop {names}',
             'status':shlex.join([str(runtime),str(run/'code/services.py'),'status','--run',str(run)])}
    for action,text in scripts.items():
        p=run/(action+'.sh');p.write_text('#!/usr/bin/env bash\nset -euo pipefail\n'+text+'\n');p.chmod(0o750)
    (run/'services.json').write_text(json.dumps(dict(units=list(units),prefix=prefix,gpus=gpus,boot_autostart=False),indent=2))
    print(json.dumps(dict(installed=list(units),started=False,resume=str(run/'resume.sh'))))


def status(run):
    import sqlite3
    from collections import Counter
    run=Path(run)
    with sqlite3.connect((run/'queue.sqlite').as_uri()+'?mode=ro',uri=True) as c:
        counts=dict(Counter(s for s, in c.execute('SELECT status FROM jobs')))
        errors=list(c.execute("SELECT id,error FROM jobs WHERE status like '%failed'"))
    print(json.dumps(dict(counts=counts,errors=errors),ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='action',required=True)
    a=s.add_parser('install');a.add_argument('--run',required=True);a.add_argument('--runtime',required=True);a.add_argument('--prefix',required=True);a.add_argument('--gpus',default='0,1,2,3');a.add_argument('--pythonpath',required=True);a.add_argument('--web')
    a=s.add_parser('status');a.add_argument('--run',required=True)
    a=p.parse_args()
    if a.action=='install':install(a.run,a.runtime,a.prefix,[int(g) for g in a.gpus.split(',')],a.pythonpath,a.web)
    else:status(a.run)
