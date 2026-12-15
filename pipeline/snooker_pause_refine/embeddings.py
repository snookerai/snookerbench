"""Offline resident DINO encoder with content/config checked per-video caches."""
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

import numpy as np


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()


def atomic(path,value):
    path=Path(path);temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False));temp.replace(path)


def normalize(x):
    x=np.asarray(x,dtype=np.float32)
    if x.ndim!=2 or not len(x) or not np.isfinite(x).all():raise ValueError('invalid embeddings')
    norm=np.linalg.norm(x,axis=1,keepdims=True)
    if (norm<1e-8).any():raise ValueError('zero embedding')
    return x/norm


class Encoder:
    def __init__(self,model,device='cuda:0',batch_size=64):
        from snooker_view_classifier.model_backend import DinoBackend
        import torch
        torch.set_num_threads(2)
        self.backend=DinoBackend(model,device=device).load();self.batch_size=batch_size
        self.identity=dict(weights=digest(Path(model)/'model.safetensors'),config=digest(Path(model)/'config.json'),
                           processor=digest(Path(model)/'preprocessor_config.json'),device=device)

    def encode(self,rows,output,seed=None):
        output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
        ids=[str(Path(r['image']).resolve(strict=True)) for r in rows]
        signature=hashlib.sha256(json.dumps(dict(images=ids,identity=self.identity),sort_keys=True).encode()).hexdigest()
        if output.exists():
            data=np.load(output,allow_pickle=False)
            if data['signature'].item()!=signature:raise ValueError('embedding input/model changed')
            return data['embeddings']
        seed=seed or {};values=[seed.get(p) for p in ids];missing=[i for i,v in enumerate(values) if v is None];started=time.monotonic()
        for i in range(0,len(missing),self.batch_size):
            indexes=missing[i:i+self.batch_size];encoded=self.backend.encode([ids[j] for j in indexes])
            for j,v in zip(indexes,encoded):values[j]=v
            if i%(self.batch_size*10)==0:print(f'EMBED {i}/{len(missing)} new; {len(ids)-len(missing)} cached; {time.monotonic()-started:.1f}s',flush=True)
        values=normalize(np.asarray(values))
        temp=output.with_suffix('.partial.npz')
        np.savez_compressed(temp,signature=signature,embeddings=values,ids=np.asarray(ids));temp.replace(output)
        return values


def references(snapshot):
    """Interior reviewed examples; automatic live controls retain their distinct origin."""
    from PIL import Image
    import cv2
    result=[];seen=set()
    for case in snapshot['cases']:
        for sample in case['samples'][1:4]:
            path=sample['image']
            if path in seen:continue
            seen.add(path)
            image=cv2.imread(path);image=cv2.resize(image,(320,180));hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
            mask=cv2.inRange(hsv,(35,65,35),(90,255,255));contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            area=max((cv2.contourArea(c) for c in contours),default=0)/mask.size
            role='negative' if case['item']['decision']=='not_rest' else 'fixed_wait' if area>=.08 else 'wide'
            result.append(dict(job_id=case['job_id'],cohort=case['cohort'],role=role,origin='human',image=path,seconds=sample['seconds']))
    for row in snapshot['controls']:
        if row['image'] not in seen:
            seen.add(row['image']);result.append(dict(job_id=row['job_id'],cohort=row['cohort'],role='negative',origin=row['origin'],image=row['image'],seconds=row['seconds']))
    return result


def scores(values,ref_values,refs,exclude_job=None):
    sim=normalize(values)@normalize(ref_values).T
    result={}
    for cohort in ('main','qualifier'):
        pos=[i for i,r in enumerate(refs) if r['role']=='wide' and r['cohort']==cohort and r['job_id']!=exclude_job]
        neg=[i for i,r in enumerate(refs) if r['role']=='negative' and r['job_id']!=exclude_job]
        if not pos or not neg:
            result[cohort]=None;continue
        positive=sim[:,pos].max(axis=1);negative=sim[:,neg].max(axis=1)
        result[cohort]=dict(positive=positive,negative=negative,margin=positive-negative)
    return result
