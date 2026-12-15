"""Selective output: reuse exact source-time pieces from v6 and human revisions."""
import csv,json,sqlite3,sys,uuid
from pathlib import Path


def key(row):
    return row['frame_number'],round(row['start_seconds'],6),round(row['end_seconds'],6)


def reuse_pool(root,job):
    root=Path(root);post=Path(job['post_output']);state=json.loads((post/'run.json').read_text())
    source_sha=state['identity']['source_sha256'];pool={}
    def take(rows):
        for row in rows:
            receipt=row.get('receipt')
            if row.get('kind')!='game' or not receipt or receipt['identity']['source_sha256']!=source_sha:continue
            if not all(Path(row[x]).is_file() for x in ('clip_path','thumbnail_path')):continue
            pool[key(row)]=row
    if job.get('output_dir'):
        from conservative import original_games
        take(original_games(job))
    take(json.loads((post/'segments.json').read_text()))
    for previous_root in job.get('reuse_roots',[]):
        directory=Path(previous_root)/'runs'/job['id']
        if (directory/'export_progress.json').is_file() and (directory/'segments.json').is_file():
            if json.loads((directory/'export_progress.json').read_text()).get('status')=='complete':take(json.loads((directory/'segments.json').read_text()))
    with sqlite3.connect((root/'manual.sqlite').as_uri()+'?mode=ro',uri=True) as c:
        for eid,payload in c.execute("SELECT id,payload FROM pause_exports WHERE job_id=? AND status='complete' ORDER BY created_at",(job['id'],)):
            data=json.loads(payload)
            if data['source']!=job['source'] or (data['bytes'],data['mtime_ns'])!=(job['bytes'],job['mtime_ns']):continue
            directory=root/'pause_review_exports'/eid
            if (directory/'run.json').is_file() and json.loads((directory/'run.json').read_text()).get('status')=='complete':
                take(json.loads((directory/'segments.json').read_text()))
    return pool,source_sha


def export(root,job,analysis,output,pipeline_dir,gpu,budget_check=lambda:None):
    sys.path.insert(0,str(pipeline_dir))
    from media import export_interval,write_json
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    source=Path(job['source']).resolve(strict=True);stat=source.stat()
    if (stat.st_size,stat.st_mtime_ns)!=(job['bytes'],job['mtime_ns']):raise ValueError('source changed')
    pool,sha=reuse_pool(root,job);segments=[];encoded=0;reused=0
    for g in analysis['games']:
        budget_check();row=dict(g);previous=pool.get(key(g))
        if previous:
            receipt=previous['receipt'];reused+=1
        else:
            directory=output/'clips'/g['segment_id'];sid=f"frame-{g['frame_number']:04d}"
            if directory.exists() and not (directory/(sid+'.json')).is_file():
                paths=list(directory.glob(sid+'.*'))
                if paths:
                    recovery=output/'recovery'/uuid.uuid4().hex;recovery.mkdir(parents=True)
                    for p in paths:p.replace(recovery/p.name)
            frame=dict(frame_number=g['frame_number'],start_seconds=g['start_seconds'],end_seconds=g['end_seconds'],
                       actual_start_seconds=g['start_seconds'],actual_end_seconds=g['end_seconds'])
            receipt=export_interval(source,frame,directory,encoder='h264_nvenc',hardware_decode=True,gpu_index=gpu,source_sha=sha)
            if receipt.get('reused'):reused+=1
            else:encoded+=1
        row.update(kind='game',clip_path=receipt['clip_path'],thumbnail_path=receipt['thumbnail_path'],receipt=receipt,
                   output_video_first_pts=receipt['output_video_first_pts'],reused_media=bool(previous) or bool(receipt.get('reused')))
        segments.append(row);write_json(output/'segments.json',segments)
        write_json(output/'export_progress.json',dict(status='running',exported=len(segments),total=len(analysis['games']),encoded=encoded,reused=reused))
    if (source.stat().st_size,source.stat().st_mtime_ns)!=(stat.st_size,stat.st_mtime_ns):raise ValueError('source changed during export')
    fields=['frame_number','part','segment_id','start_seconds','end_seconds','output_video_first_pts','clip_path','reused_media']
    with (output/'manifest.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows({k:r.get(k) for k in fields} for r in segments)
    result=dict(status='complete',exported=len(segments),encoded=encoded,reused=reused,
                source_verification='size_mtime_and_prior_source_sha256_receipts; source not rehashed',source_sha256=sha)
    write_json(output/'export_progress.json',result);return result
