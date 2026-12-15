"""Stable physical GPU identity, admission statistics, and a cross-queue lease."""
from contextlib import contextmanager
import ctypes
import csv
import fcntl
import io
from pathlib import Path
import re
import subprocess
import uuid

def inventory():
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.total,memory.free,utilization.encoder,utilization.decoder','--format=csv,noheader,nounits'],text=True)
    return [dict(index=int(r[0]),uuid=r[1].strip(),name=r[2].strip(),total_mib=int(r[3]),free_mib=int(r[4]),encoder=int(r[5]),decoder=int(r[6])) for r in csv.reader(io.StringIO(raw))]

def cuda_devices():
    lib=ctypes.CDLL('libcuda.so.1')
    def check(n):
        if n:raise RuntimeError(f'CUDA enumeration failed: {n}')
    check(lib.cuInit(0));n=ctypes.c_int();check(lib.cuDeviceGetCount(ctypes.byref(n)));result=[]
    class CUuuid(ctypes.Structure):_fields_=[('bytes',ctypes.c_ubyte*16)]
    for i in range(n.value):
        device=ctypes.c_int();check(lib.cuDeviceGet(ctypes.byref(device),i));value=CUuuid();check(lib.cuDeviceGetUuid(ctypes.byref(value),device))
        result.append(dict(ordinal=i,uuid='GPU-'+str(uuid.UUID(bytes=bytes(value.bytes)))))
    return result

def ordinal_for(target):
    for row in cuda_devices():
        if row['uuid']==target:return row['ordinal']
    raise RuntimeError('requested physical GPU is not visible to CUDA: '+target)

@contextmanager
def gpu_lease(directory,gpu):
    if not re.fullmatch(r'GPU-[A-Za-z0-9-]+',gpu):raise ValueError('invalid GPU UUID')
    root=Path(directory);root.mkdir(parents=True,exist_ok=True)
    with (root/(gpu+'.lock')).open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:yield
        finally:fcntl.flock(f,fcntl.LOCK_UN)
