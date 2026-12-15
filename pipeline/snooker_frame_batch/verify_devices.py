#!/usr/bin/env python3
"""Short owned decode/encode probe; assert its PID runs on requested GPU UUID."""
import argparse,json,os,subprocess,sys,time
from gpu import inventory,ordinal_for

def check(source,target):
    os.environ['CUDA_VISIBLE_DEVICES']=target;ordinal=ordinal_for(target)
    cmd=['ffmpeg','-v','error','-nostdin','-threads','1','-re','-hwaccel','cuda','-hwaccel_device',str(ordinal),'-hwaccel_output_format','cuda','-c:v','h264_cuvid','-surfaces','32','-gpu',str(ordinal),'-i',source,'-t','5','-an','-c:v','h264_nvenc','-gpu',str(ordinal),'-preset','p4','-f','null','-']
    process=subprocess.Popen(cmd,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True);seen=set()
    try:
        deadline=time.monotonic()+20
        while process.poll() is None and time.monotonic()<deadline:
            raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader,nounits'],text=True)
            for line in raw.splitlines():
                pid,device=[x.strip() for x in line.split(',')]
                if int(pid)==process.pid:seen.add(device)
            time.sleep(.25)
        if process.poll() is None:process.terminate()
        _,error=process.communicate(timeout=10)
    finally:
        if process.poll() is None:process.kill();process.wait()
    if process.returncode or error.strip() or seen!={target}:raise RuntimeError(json.dumps(dict(target=target,ordinal=ordinal,seen=sorted(seen),returncode=process.returncode,error=error)))
    print(json.dumps(dict(gpu_uuid=target,cuda_ordinal=ordinal,observed_gpu_uuids=sorted(seen),verified=True)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--gpu');a=p.parse_args()
    if a.gpu:check(a.source,a.gpu)
    else:
        for device in inventory():subprocess.run([sys.executable,__file__,'--source',a.source,'--gpu',device['uuid']],check=True)
