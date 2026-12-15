#!/usr/bin/env python3
"""Collect verified per-game outputs using exact download names and immutable hardlinks."""
import argparse,csv,fcntl,hashlib,json,math,os,re,shutil,tempfile
from collections import defaultdict
from datetime import datetime,timezone
from pathlib import Path

FORMAT='snooker-download-output/v1'


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile('w',dir=path.parent,delete=False) as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);temp=Path(f.name)
    temp.replace(path)


def write_csv(path,fields,rows):
    path=Path(path)
    with tempfile.NamedTemporaryFile('w',newline='',dir=path.parent,delete=False) as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows);temp=Path(f.name)
    temp.replace(path)


def rows(path):
    with Path(path).open(newline='') as f:return list(csv.DictReader(f))


def safe_name(name):
    if name in ('','.','..') or '/' in name or '\x00' in name or len(name.encode())>255:raise ValueError('invalid match directory name')
    return name


def match_identity(workspace,source):
    origin=(workspace/'origin_videos').resolve(strict=True);source=source.resolve(strict=True)
    if source.is_relative_to(origin):
        relative=source.relative_to(origin)
        if len(relative.parts)<2:raise ValueError('original video must be inside its own download directory')
        name=safe_name(relative.parts[0]);provider='wst';download=str(Path('downloads/2026-world-championship')/relative)
        if not (workspace/download).samefile(source):raise ValueError('download compatibility path does not match source')
    else:
        # Never infer a session identity from player names in a full-match title.
        name=safe_name(source.stem);download=''
        ident=re.search(r'\[([\w-]{11})\]$',name)
        provider='youtube' if ident or 'youtube_wst' in source.parts else 'external'
    content=re.search(r'\[([^\[\]]+)\]$',name)
    return dict(match_name=name,provider=provider,content_id=content[1] if content else '',download_relative_path=download)


def hardlink(source,target):
    source=Path(source).resolve(strict=True);target=Path(target)
    if target.is_symlink():raise FileExistsError('refusing an existing symlink: '+str(target))
    if target.exists():
        if not target.samefile(source):raise FileExistsError('existing file is not the registered hardlink: '+str(target))
        return False
    target.parent.mkdir(parents=True,exist_ok=True)
    if source.stat().st_dev!=target.parent.stat().st_dev:raise OSError('hardlink requires the same filesystem; no large copy was attempted')
    os.link(source,target)
    if not target.samefile(source):raise OSError('hardlink identity check failed')
    return True


def same_collection_identity(old,new):
    stable=('format','manifest_sha256','config_sha256')
    return all(old.get(k)==new.get(k) for k in stable) and Path(old['run']).resolve(strict=True)==Path(new['run']).resolve(strict=True)


def organize(workspace,run,output_name="output"):
    # Preserve the public wst-batch-download alias in generated absolute paths.
    workspace=Path(workspace).expanduser().absolute();physical=workspace.resolve(strict=True);run=Path(run).resolve(strict=True)
    verification=json.loads((run/'verification.json').read_text())
    if verification.get('status')!='verified' or verification.get('errors'):raise ValueError('only a verified final run may be collected')
    snapshot=json.loads((run/'human_snapshot.json').read_text());jobs={j['id']:j for j in snapshot['jobs']}
    manifest=rows(run/'dataset_manifest.csv')
    if not manifest:raise ValueError('empty input manifest')
    grouped=defaultdict(list)
    for row in manifest:grouped[row['job_id']].append(row)
    identities={};names={};used=set()
    for jid,group in grouped.items():
        if jid not in jobs:raise ValueError('job is missing from frozen snapshot')
        job=jobs[jid];source=Path(job['source']).resolve(strict=True)
        if (source.stat().st_size,source.stat().st_mtime_ns)!=(job['bytes'],job['mtime_ns']):raise ValueError('source changed: '+jid)
        identity=match_identity(workspace,source);name=identity['match_name']
        if name in names and names[name]!=jid:raise ValueError('two source jobs would share one match directory: '+name)
        names[name]=jid;identities[jid]=identity
        for row in group:
            sid=row['segment_id']
            if not re.fullmatch(r'frame-\d{4}(?:-[a-z])?',sid) or (jid,sid) in used:raise ValueError('invalid or duplicate segment ID')
            used.add((jid,sid))
            a,b=float(row['start_seconds']),float(row['end_seconds'])
            if not all(math.isfinite(t) for t in (a,b)) or not 0<=a<b or abs(b-a-float(row['duration_seconds']))>.01:raise ValueError('invalid source interval')
            if Path(row['source']).resolve()!=source:raise ValueError('manifest source mismatch')
            for key in ('clip_path','thumbnail_path'):
                p=Path(row[key]).resolve(strict=True)
                if not p.is_file() or p.stat().st_dev!=physical.stat().st_dev:raise OSError('missing media or another filesystem: '+str(p))
    if not re.fullmatch(r'output(?:-[a-zA-Z0-9_-]+)?',output_name):raise ValueError('output name must be output or output-VERSION')
    output=workspace/output_name
    if output.is_symlink():raise ValueError('output must be a real directory')
    identity=dict(format=FORMAT,run=str(run),manifest_sha256=digest(run/'dataset_manifest.csv'),config_sha256=digest(run/'config.json'))
    marker=output/'collection.json'
    if output.exists() and any(output.iterdir()) and not marker.is_file():raise FileExistsError('nonempty output directory is not a managed collection')
    if marker.is_file():
        old=json.loads(marker.read_text())
        if not same_collection_identity(old['identity'],identity):raise ValueError('output belongs to a different frozen run; use a new version')
    output.mkdir(exist_ok=True)
    with (output/'.collect.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # Re-check after acquiring the lock, before publishing any files.
        if marker.is_file() and not same_collection_identity(json.loads(marker.read_text())['identity'],identity):raise ValueError('collection identity changed')
        atomic_json(marker,dict(identity=identity,status='building'))
        all_rows=[];matches=[];new_links=0;existing_links=0;apparent=0
        try:
            for jid,group in grouped.items():
                info=identities[jid];name=info['match_name'];directory=output/name
                if directory.resolve().parent!=output.resolve() or directory.is_symlink():raise ValueError('unsafe match directory')
                directory.mkdir(exist_ok=True)
                if (directory/'games').is_symlink():raise ValueError('games directory must not be a symlink')
                collected=[];old_segments=run/'runs'/jid/'segments.json'
                original={s['segment_id']:s for s in json.loads(old_segments.read_text())} if old_segments.exists() else {}
                segments=[]
                for row in group:
                    sid=row['segment_id'];new=dict(row,**info)
                    for key in ('clip_path','thumbnail_path'):
                        source=Path(row[key]);extension=source.suffix.lower()
                        if extension not in ('.mp4','.mkv','.webm','.jpg','.jpeg','.png'):raise ValueError('unsupported media extension')
                        target=directory/'games'/(sid+extension)
                        created=hardlink(source,target);new_links+=created;existing_links+=not created;apparent+=target.stat().st_size
                        new['legacy_'+key]=str(source);new[key]=str(target)
                    new.update(workspace_clip_path=str(Path(output_name)/name/'games'/Path(new['clip_path']).name),relative_clip_path=str(Path('games')/Path(new['clip_path']).name),storage_mode='hardlink')
                    collected.append(new);all_rows.append(new)
                    segment=dict(original.get(sid,{}),**{k:new[k] for k in ('clip_path','thumbnail_path')})
                    segment['legacy_clip_path']=row['clip_path'];segment['segment_id']=sid
                    if segment.get('receipt'):
                        atomic_json(directory/'provenance/receipts'/(sid+'.json'),segment['receipt'])
                        segment['receipt']=dict(segment['receipt'],clip_path=new['clip_path'],thumbnail_path=new['thumbnail_path'])
                    segments.append(segment)
                fields=list(manifest[0])+['match_name','provider','content_id','download_relative_path','workspace_clip_path','relative_clip_path','storage_mode','legacy_clip_path','legacy_thumbnail_path']
                write_csv(directory/'manifest.csv',fields,collected);atomic_json(directory/'segments.json',segments)
                atomic_json(directory/'source.json',dict(job_id=jid,**info,source=group[0]['source'],source_sha256=group[0]['source_sha256'],source_bytes=jobs[jid]['bytes'],source_mtime_ns=jobs[jid]['mtime_ns'],processing_run=str(run),time_axis='original_source_seconds'))
                # Preserve final decision/cached evidence and original per-game plans.
                evidence=directory/'provenance';evidence.mkdir(exist_ok=True)
                for source_folder,prefix in ((run/'runs'/jid,'final_'),(Path(jobs[jid]['output_dir']) if jobs[jid].get('output_dir') else None,'original_')):
                    if source_folder is None or not source_folder.is_dir():continue
                    for filename in ('analysis.json','scores.json','embeddings.npz','plan.json','score_history.json','coarse_reads.json','exports.json','export_progress.json'):
                        source=source_folder/filename
                        if source.is_file():shutil.copy2(source,evidence/(prefix+filename))
                human=next((r for r in snapshot['reviews'] if r['job_id']==jid),None)
                atomic_json(directory/'human_review.json',human or dict(job_id=jid,revision=0,items=[],human_reviewed=False))
                matches.append(dict(job_id=jid,**info,source=group[0]['source'],frames=len(group),manifest=str(directory/'manifest.csv'),status='complete'))
            fields=list(manifest[0])+['match_name','provider','content_id','download_relative_path','workspace_clip_path','relative_clip_path','storage_mode','legacy_clip_path','legacy_thumbnail_path']
            write_csv(output/'dataset_manifest.csv',fields,all_rows)
            write_csv(output/'matches.csv',['job_id','match_name','provider','content_id','download_relative_path','source','frames','manifest','status'],matches)
            for filename in ('removed_pauses.csv','retained_candidates.csv','human_feedback.csv'):
                source=run/filename
                if source.is_file():
                    data=rows(source)
                    for row in data:row.update(identities[row['job_id']])
                    with source.open(newline='') as f:headers=next(csv.reader(f))
                    write_csv(output/filename,headers+['match_name','provider','content_id','download_relative_path'],data)
            registry=[]
            for folder in sorted((workspace/'origin_videos').iterdir()):
                if not folder.is_dir():continue
                jid=names.get(folder.name);registry.append(dict(match_name=folder.name,provider='wst',job_id=jid or '',status='complete' if jid else 'not_in_final_split',frames=len(grouped[jid]) if jid else 0))
            registry.extend(dict(match_name=m['match_name'],provider=m['provider'],job_id=m['job_id'],status='complete',frames=m['frames']) for m in matches if m['provider']!='wst')
            write_csv(output/'download_catalog.csv',['match_name','provider','job_id','status','frames'],registry)
            provenance=output/'provenance';provenance.mkdir(exist_ok=True)
            for filename in ('config.json','verification.json','human_snapshot.json','new_media_verification.json','delivery_verification.json'):
                if (run/filename).is_file():shutil.copy2(run/filename,provenance/filename)
            summary=dict(source_videos=len(matches),clips=len(all_rows),wst_sources=sum(m['provider']=='wst' for m in matches),external_sources=sum(m['provider']!='wst' for m in matches),download_entries_not_processed=sum(m['status']!='complete' for m in registry),new_hardlinks=new_links,existing_hardlinks=existing_links,new_media_payload_bytes=0,apparent_media_bytes=apparent,manifest=str(output/'dataset_manifest.csv'))
            atomic_json(output/'summary.json',summary);atomic_json(marker,dict(identity=identity,status='complete',completed_at=datetime.now(timezone.utc).isoformat(),summary=summary))
            print(json.dumps(summary,ensure_ascii=False));return summary
        except Exception as e:
            atomic_json(marker,dict(identity=identity,status='failed',error=str(e)));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',required=True);p.add_argument('--run',required=True);p.add_argument('--output-name',default='output');a=p.parse_args();organize(a.workspace,a.run,a.output_name)
