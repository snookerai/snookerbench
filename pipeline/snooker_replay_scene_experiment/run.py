"""Isolated one-match replay-first experiment with optional verified scan reuse."""
import argparse
import collections
import fcntl
import hashlib
import json
import math
import os
import shutil
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'core'))
sys.path.insert(0,str(HERE))
import pipeline as p
import label_mapping as lm


def verify_parent_scan(parent,source,templates):
    parent=Path(parent).resolve()
    summary=json.loads((parent/'summary.json').read_text())
    if summary.get('status')!='complete':raise ValueError('parent scan must be complete')
    config=json.loads((parent/'config.json').read_text())
    if p.digest(source)!=config['source_sha256']:raise ValueError('parent source hash differs')
    if summary['identity']!=config['identity']:raise ValueError('parent identity differs')
    fingerprint={key:value for key,value in config.items() if key!='identity'}
    if hashlib.sha256(json.dumps(fingerprint,sort_keys=True).encode()).hexdigest()!=config['identity']:
        raise ValueError('parent configuration fingerprint differs')
    approved_v1={'pipeline.py':'0f4feb79bdbf4e82a510de181cfe0b77b62ca9d02fe1b0192657b7b2df493e6e',
                 'timeline.py':'d63d93bd4460a818b4e3daebb5b760ed1c9555d9bb5bd056ce8e9ef0c5033702'}
    frozen_core={name:p.digest(HERE/'core'/name) for name in ['pipeline.py','timeline.py']}
    if config.get('code') not in [approved_v1,frozen_core]:
        raise ValueError('unsupported parent scanner implementation; omit --parent-scan for a fresh scan')
    if [p.digest(t) for t in templates]!=[t['sha256'] for t in config['templates']]:
        raise ValueError('parent template hash differs')
    settings=config['settings']
    for key in ['threshold','pre_seconds','post_seconds','chunk_seconds']:
        if settings[key]!=p.DEFAULTS[key]:raise ValueError(f'parent scan setting differs: {key}')
    metadata=json.loads((parent/'source_metadata.json').read_text());n=metadata['frames'];fps=metadata['fps']
    p.frame_bounds_to_pts(0,n,metadata['pts'],metadata['terminal'])
    if summary['frames']!=n or summary['preserved_output_frames']!=n:raise ValueError('incomplete parent frame coverage')
    chunks=[];hits=[];cursor=0;fingerprints={}
    chunk_frames=max(1,round(settings['chunk_seconds']*fps))
    for index,file in enumerate(sorted((parent/'scan').glob('chunk-*.json'))):
        data=json.loads(file.read_text());chunk=data['chunk']
        if cursor>=n:raise ValueError('parent scan coverage has extra chunks')
        expected=dict(index=index,start_frame=cursor,end_frame=min(n,cursor+chunk_frames),start_seconds=metadata['pts'][cursor])
        if (data.get('identity')!=config['identity'] or chunk!=expected or cursor>=n
                or data['decoded_frames']!=chunk['end_frame']-chunk['start_frame']
                or any(type(h['frame']) is not int or not cursor<=h['frame']<chunk['end_frame']
                       or not math.isfinite(h['mse']) or not 0<=h['mse']<=settings['threshold'] for h in data['hits'])):
            raise ValueError('parent scan coverage/checkpoint invalid')
        cursor=chunk['end_frame'];chunks.append(data);hits.extend(data['hits']);fingerprints[file.name]=p.digest(file)
    if cursor!=n:raise ValueError('parent scan coverage incomplete')
    events=p.make_events(hits,n,fps,settings['pre_seconds'],settings['post_seconds'])
    cached=json.loads((parent/'events.json').read_text())
    if len(events)!=len(cached) or any(any(old.get(k)!=v for k,v in e.items()) for old,e in zip(cached,events)):
        raise ValueError('parent event list does not match hits')
    provenance=dict(parent=str(parent),parent_identity=config['identity'],reused_scan=True,
        source_sha256=config['source_sha256'],scanned_frames=n,
        files={name:p.digest(parent/name) for name in ['config.json','summary.json','source_metadata.json','events.json']},
        scan_sha256=fingerprints)
    return dict(metadata=metadata,chunks=chunks,provenance=provenance)


def save_once(path,data):
    path=Path(path)
    if path.exists():
        if json.loads(path.read_text())!=data:raise ValueError(f'changed immutable experiment input/result: {path}')
    else:p.atomic_json(path,data)


def execute(source,output,templates,legacy_root=None,parent_scan=None,workers=2,reserve_gb=20):
    source=Path(source).resolve(strict=True);output=Path(output).resolve()
    output.parent.mkdir(parents=True,exist_ok=True)
    with (output.parent/('.'+output.name+'.experiment.lock')).open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        verified=verify_parent_scan(parent_scan,source,templates) if parent_scan else None
        options=dict(encoder='libx264',workers=workers,reserve_gb=reserve_gb,pairing_strategy='sequential',
                     experiment_code={str(file.relative_to(HERE)):p.digest(file)
                         for file in [HERE/'run.py',HERE/'label_mapping.py']},
                     parent_scan=verified['provenance'] if verified else None)
        metadata=verified['metadata'] if verified else p.read_source(source)
        state=None;legacy=None
        if legacy_root:
            legacy_root=Path(legacy_root).resolve(strict=True)
            state_path=legacy_root/'view_classification/dinov3/manual_annotation/annotation_state.json'
            raw=state_path.read_bytes();state=json.loads(raw)
            legacy=lm.legacy_intervals(state,legacy_root,metadata['fps'])
            bounds=lm.read_scene_bounds(legacy_root/'scenes.csv',metadata['fps'])
            if max(b for a,b in bounds.values())!=metadata['frames']:raise ValueError('legacy timeline has different length')
            options['legacy_inputs']=dict(state_path=str(state_path),state_sha256=hashlib.sha256(raw).hexdigest(),
                scenes_csv_sha256=p.digest(legacy_root/'scenes.csv'),revision=state['revision'],
                refinements={r['refinement_evidence']:r['refinement_evidence_sha256'] for r in legacy if r['refinement_evidence']})
        config=p.initialize(source,output,templates,options)
        p.require_space(output,int(reserve_gb*1024**3),config['source_bytes']*12)
        (output/'inputs').mkdir(exist_ok=True);(output/'code').mkdir(exist_ok=True)
        for file in [HERE/'run.py',HERE/'label_mapping.py',HERE/'core/pipeline.py',HERE/'core/timeline.py']:
            dest=output/'code'/file.relative_to(HERE);dest.parent.mkdir(exist_ok=True,parents=True)
            if dest.exists() and p.digest(dest)!=p.digest(file):raise ValueError('experiment code snapshot changed')
            if not dest.exists():shutil.copy2(file,dest)
        if state is not None:
            save_once(output/'inputs/annotation_state.json',state)
            save_once(output/'inputs/legacy_intervals.json',legacy)
            dest=output/'inputs/scenes.csv'
            if dest.exists() and p.digest(dest)!=options['legacy_inputs']['scenes_csv_sha256']:raise ValueError('snapshot CSV changed')
            if not dest.exists():shutil.copy2(legacy_root/'scenes.csv',dest)
            directory=output/'inputs/refinements';directory.mkdir(exist_ok=True)
            for file,sha in options['legacy_inputs']['refinements'].items():
                dest=directory/(sha+'.json')
                if dest.exists() and p.digest(dest)!=sha:raise ValueError('refinement snapshot changed')
                if not dest.exists():shutil.copy2(file,dest)
        if verified:
            save_once(output/'parent_scan.json',verified['provenance'])
            for data in verified['chunks']:
                checkpoint=dict(data,identity=config['identity'],reused=True,
                                imported_from_parent_identity=verified['provenance']['parent_identity'])
                save_once(output/'scan'/f"chunk-{data['chunk']['index']:05d}.json",checkpoint)
            print(f"VERIFIED_SCAN_IMPORTED frames={metadata['frames']} chunks={len(verified['chunks'])}",flush=True)
        result=p.run(source,output,templates,options)
        if state is not None:
            rows=lm.map_labels(json.loads((output/'manifest.json').read_text()),legacy,
                {c['id']:c['name'] for c in state['categories'] if c.get('scope')=='primary' and c.get('enabled')})
            save_once(output/'manifest.labels.json',rows)
            p.write_csv(output/'manifest.labels.csv',[dict(row,legacy_overlaps=json.dumps(row['legacy_overlaps'],ensure_ascii=False)) for row in rows])
            stats=dict(legacy_revision=state['revision'],segments=len(rows),status_counts=dict(collections.Counter(r['mapping_status'] for r in rows)),
                       reason_counts=dict(collections.Counter(r['mapping_reason'] for r in rows)),
                       inherited_labels=dict(collections.Counter(r['label_name'] for r in rows if r['mapping_status']=='inherited_human_label')),
                       old_database_modified=False,new_human_review_claimed=False)
            save_once(output/'label_mapping_summary.json',stats)
            if p.digest(state_path)!=options['legacy_inputs']['state_sha256']:raise ValueError('legacy state changed during experiment')
        summary=dict(result,experiment_status='complete',label_mapping=stats if state is not None else None)
        # Elapsed time belongs to the current attempt, while input snapshots stay immutable.
        p.atomic_json(output/'experiment_summary.json',summary)
        print('SCENE_EXPERIMENT_COMPLETE '+json.dumps(summary,ensure_ascii=False),flush=True)
        return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['source','output']:parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--template',type=Path,action='append',required=True)
    parser.add_argument('--parent-scan',type=Path)
    parser.add_argument('--legacy-root',type=Path)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--reserve-gb',type=float,default=20)
    args=parser.parse_args()
    try:execute(args.source,args.output,args.template,args.legacy_root,args.parent_scan,args.workers,args.reserve_gb)
    except BaseException as error:
        # Do not overwrite an unrelated run's status if preparation/configuration failed.
        print('SCENE_EXPERIMENT_FAILED '+repr(error),file=sys.stderr,flush=True)
        raise


if __name__=='__main__':main()
