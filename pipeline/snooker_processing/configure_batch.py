#!/usr/bin/env python3
"""Initialize a new multi-GPU per-game batch and isolated service names. Does not start."""
import argparse,json,re,shlex,subprocess,sys
from pathlib import Path


def configure(workspace,name,inventory,gpus,runtime,tesseract):
    workspace=Path(workspace).resolve(strict=True)
    if not re.fullmatch(r'[a-z0-9][a-z0-9-]{0,63}',name):raise ValueError('batch name must be lowercase letters, digits or hyphens')
    root=workspace/'frame_batches'/name
    if root.exists():raise FileExistsError('choose a new batch name')
    tools=Path(__file__).resolve().parents[1];batch=tools/'snooker_frame_batch';pipeline=tools/'snooker_frame_splitter';post=tools/'snooker_intermission'
    subprocess.run([str(runtime),str(batch/'batch.py'),'init','--root',str(root),'--inventory',str(Path(inventory).resolve()),'--pipeline-dir',str(pipeline),'--gpus',gpus,'--lease-dir',str(workspace/'.runtime/snooker_gpu_locks'),'--tesseract',str(tesseract),'--reserve-gib','100','--ocr-workers','4'],check=True)
    sys.path.insert(0,str(batch))
    from store import Store
    from releases import prepare_upgrade
    from manage import render_units,systemctl
    store=Store(root);store.pause(True)
    prepare_upgrade(store,pipeline,batch,post,'final',retry_known=False)
    prefix='snooker-'+name
    mapping=dict(gpus=[f'{prefix}-gpu{i}.service' for i,_ in enumerate(store.config['gpus'])],post=prefix+'-post.service')
    store.config.update(batch_root=str(root),runtime_path=str(Path(runtime).resolve()),service_units=mapping)
    (root/'config.json').write_text(json.dumps(store.config,ensure_ascii=False,indent=2))
    units=render_units(store.config)
    target=Path.home()/'.config/systemd/user';target.mkdir(parents=True,exist_ok=True)
    for key in units:
        if (target/key).exists():raise FileExistsError('service already exists: '+key)
    for key,text in units.items():(target/key).write_text(text)
    systemctl('daemon-reload')
    for action in ('stop','resume','status'):
        cmd=[str(Path(runtime).resolve()),store.config['runner_dir']+'/manage.py',action,'--root',str(root)]
        script=root/(action+'.sh');script.write_text('#!/usr/bin/env bash\nset -euo pipefail\n'+shlex.join(cmd)+'\n');script.chmod(0o750)
    print(json.dumps(dict(batch=str(root),started=False,resume=str(root/'resume.sh'))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',required=True);p.add_argument('--name',required=True);p.add_argument('--inventory',required=True);p.add_argument('--gpus',default='0,1,2,3');p.add_argument('--runtime',required=True);p.add_argument('--tesseract',required=True);a=p.parse_args()
    configure(a.workspace,a.name,a.inventory,a.gpus,a.runtime,a.tesseract)
