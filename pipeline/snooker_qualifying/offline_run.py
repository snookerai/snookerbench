"""Run a local inference script with outbound network connections denied."""
import json
import os
import runpy
import sys
import time
from pathlib import Path


def deny_network(event,args):
    if event in ('socket.connect','urllib.Request'):
        raise RuntimeError('Offline inference forbids network/model-service requests')


def main():
    if len(sys.argv)<2:raise SystemExit('offline_run.py SCRIPT [ARGS...]')
    script=Path(sys.argv[1]).resolve();sys.argv=sys.argv[1:]
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',YOLO_OFFLINE='true')
    sys.addaudithook(deny_network)
    print(json.dumps(dict(offline_entry=str(script),outbound_network='denied',start=time.time())),flush=True)
    sys.path.insert(0,str(script.parent));runpy.run_path(str(script),run_name='__main__')


if __name__=='__main__':main()
