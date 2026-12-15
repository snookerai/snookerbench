#!/usr/bin/env python3
"""Unified download-workspace entry point; each pipeline stays in its own process."""
import argparse,os,subprocess,sys
from pathlib import Path


def main(default_workspace=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workspace',default=default_workspace or os.environ.get('WST_WORKSPACE') or Path.cwd())
    sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('collect',help='Organize an already verified final run; no inference or encoding')
    a.add_argument('--run',required=True);a.add_argument('--output-name',default='output')
    a=sub.add_parser('inventory',help='Discover original long match videos')
    a.add_argument('sources',nargs='+');a.add_argument('--output',required=True);a.add_argument('--year',default=2026,type=int);a.add_argument('--min-seconds',type=float,default=3600)
    a=sub.add_parser('init',help='Configure a fresh multi-GPU batch; does not start it')
    a.add_argument('--name',required=True);a.add_argument('--inventory',required=True);a.add_argument('--gpus',default='0,1,2,3');a.add_argument('--tesseract')
    a=sub.add_parser('references',help='Resolve portable reference assets at this installation')
    a.add_argument('--output',required=True)
    a=p.parse_args();workspace=Path(a.workspace).expanduser().absolute();tools=Path(__file__).resolve().parents[1]
    if a.command=='collect':
        from organize_workspace import organize
        organize(workspace,a.run,a.output_name);return
    if a.command=='inventory':cmd=[tools/'snooker_frame_batch/inventory.py',*a.sources,'--output',a.output,'--year',a.year,'--min-seconds',a.min_seconds]
    elif a.command=='references':cmd=[tools/'snooker_processing/reference_bundle.py','resolve','--source',tools/'reference_bundle','--output',a.output]
    else:cmd=[tools/'snooker_processing/configure_batch.py','--workspace',workspace,'--name',a.name,'--inventory',a.inventory,'--gpus',a.gpus,'--runtime',workspace/'.runtime/run-python' if (workspace/'.runtime/run-python').is_file() else sys.executable,'--tesseract',a.tesseract or workspace/'.runtime/ocr-local/tesseract']
    # sys.executable omits the .runtime wrapper, so carry its effective vendor path
    # into spawned stages. Shell metacharacters in names are never evaluated.
    env=dict(os.environ,PYTHONPATH=os.pathsep.join(sys.path))
    subprocess.run([sys.executable,*map(str,cmd)],check=True,env=env)


if __name__=='__main__':main()
