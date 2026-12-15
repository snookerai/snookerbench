#!/usr/bin/env python3
"""Export/resolve portable reference images without copying source videos or databases."""
import argparse,copy,hashlib,json,shutil
from pathlib import Path


def export(source,output):
    source=Path(source).resolve();output=Path(output).resolve()
    if output.exists():raise FileExistsError('choose a new reference directory')
    output.mkdir(parents=True);(output/'images').mkdir()
    refs=json.loads((source/'references.json').read_text())
    snapshot=json.loads((source/'reference_snapshot.json' if (source/'reference_snapshot.json').is_file() else source/'human_snapshot.json').read_text())
    # Only visual references needed for fresh-rack validation, no queue or database.
    fresh=dict(cases=[dict(job_id=c['job_id'],item=c['item'],samples=c['samples']) for c in snapshot['cases'] if c['item']['decision']=='rest'])
    hashes={}
    def image_path(row):
        path=Path(row['image']);sha=hashlib.sha256(path.read_bytes()).hexdigest();target=Path('images')/(sha+path.suffix.lower())
        if not (output/target).is_file():shutil.copy2(path,output/target)
        row['image']=str(target);hashes[str(target)]=sha
    for r in refs:image_path(r)
    for c in fresh['cases']:
        for r in c['samples']:image_path(r)
    for name,data in [('references.json',refs),('fresh_snapshot.json',fresh),('image_hashes.json',hashes)]:
        (output/name).write_text(json.dumps(data,ensure_ascii=False,indent=2))
    shutil.copy2(source/'reference_embeddings.npz',output/'reference_embeddings.npz')
    print(json.dumps(dict(images=len(hashes),references=len(refs),output=str(output))))


def resolve(source,output):
    source=Path(source).resolve();output=Path(output).resolve()
    if output.exists():raise FileExistsError('choose a new resolved directory')
    hashes=json.loads((source/'image_hashes.json').read_text())
    for name,sha in hashes.items():
        p=(source/name).resolve(strict=True)
        if not p.is_relative_to(source) or hashlib.sha256(p.read_bytes()).hexdigest()!=sha:raise ValueError('reference image changed: '+name)
    refs=json.loads((source/'references.json').read_text());fresh=json.loads((source/'fresh_snapshot.json').read_text())
    for row in refs+[r for c in fresh['cases'] for r in c['samples']]:
        if row['image'] not in hashes:raise ValueError('unverified reference image')
        row['image']=str((source/row['image']).resolve())
    output.mkdir(parents=True)
    for name,data in [('references.json',refs),('fresh_snapshot.json',fresh)]:
        (output/name).write_text(json.dumps(data,ensure_ascii=False,indent=2))
    shutil.copy2(source/'reference_embeddings.npz',output/'reference_embeddings.npz')
    print(str(output))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['export','resolve']);p.add_argument('--source',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    (export if a.action=='export' else resolve)(a.source,a.output)
