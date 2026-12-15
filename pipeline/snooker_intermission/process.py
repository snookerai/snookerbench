#!/usr/bin/env python3
"""Resumable post-split analysis; preserve original games and export pause cores."""
import argparse,bisect,csv,hashlib,json,re,sys,uuid
from pathlib import Path
from pause_rules import candidates,verify,adjust_frames

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()

def code_hash(folder):
    h=hashlib.sha256()
    for p in sorted(Path(folder).iterdir()):
        if p.is_file() and p.suffix in ('.py','.json'):h.update(p.name.encode());h.update(p.read_bytes())
    return h.hexdigest()

def atomic(path,value):
    path=Path(path);temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2));temp.replace(path)

def quarantine_unreceipted(output):
    """Keep interrupted exports without requiring the batch runner's layout."""
    output=Path(output);clips=output/'clips'
    if not clips.is_dir():return []
    groups={};moved=[]
    for path in clips.iterdir():
        match=re.match(r'^(frame-\d+)\.',path.name)
        if match and path.is_file():groups.setdefault(match[1],[]).append(path)
    for sid,paths in groups.items():
        if (clips/(sid+'.json')).exists():continue
        recovery=output/'recovery'/uuid.uuid4().hex;recovery.mkdir(parents=True)
        for path in paths:path.replace(recovery/path.name);moved.append(str(recovery/path.name))
    return moved

def export_segments(source,frames,breaks,originals,changed,output,media,root,source_sha,budget_check=None,export_breaks=False,key_index=None):
    output=Path(output);keys=media.keyframe_index(source) if key_index is None else key_index;result=[]
    def emit(frame,kind):
        if budget_check:budget_check()
        directory=output/('games' if kind=='game' else 'breaks');quarantine_unreceipted(directory)
        f=dict(frame);start=f['actual_start_seconds'];key=next((k for k in keys if abs(k['pts']-start)<1e-5),None)
        encoder='copy' if key is not None and (start<=.1 or key['dts'] is not None) else 'libx264'
        if encoder=='copy':f['copy_seek_seconds']=0 if key==keys[0] else max(0.,key['dts']-.001)
        receipt=media.export_interval(source,f,directory/'clips',encoder=encoder,source_sha=source_sha)
        return dict(kind=kind,frame_number=f['frame_number'],frame_score=f.get('frame_score'),start_seconds=f['actual_start_seconds'],end_seconds=f['actual_end_seconds'],clip_path=receipt['clip_path'],thumbnail_path=receipt['thumbnail_path'],reused_original=False,receipt=receipt)
    for index,f in enumerate(frames):
        if index in changed:result.append(emit(f,'game'))
        else:
            r=originals[index]
            if not Path(r['clip_path']).is_file():raise ValueError('original completed game export is missing')
            result.append(dict(kind='game',frame_number=f['frame_number'],frame_score=f.get('frame_score'),start_seconds=f.get('actual_start_seconds',f['start_seconds']),end_seconds=f.get('actual_end_seconds',f['end_seconds']),clip_path=r['clip_path'],thumbnail_path=r['thumbnail_path'],reused_original=True,receipt=r))
    for i,b in enumerate(breaks,1):
        if not export_breaks:
            result.append(dict(kind='intermission',frame_number=i,start_seconds=b['start_seconds'],end_seconds=b['end_seconds'],clip_path=None,thumbnail_path=None,reused_original=False,receipt=None,timestamps_only=True))
            continue
        frame=dict(frame_number=i,start_seconds=b['start_seconds'],end_seconds=b['end_seconds'],actual_start_seconds=b['start_seconds'],actual_end_seconds=b['end_seconds'])
        result.append(emit(frame,'intermission'))
    return result

def montage(rows,candidate,path):
    from PIL import Image,ImageDraw
    a,b=candidate['start_seconds'],candidate['end_seconds'];times=[max(0,a-20),a+(b-a)*.3,a+(b-a)*.7,b+20];canvas=Image.new('RGB',(1280,405),'#eef3ed');draw=ImageDraw.Draw(canvas)
    for i,t in enumerate(times):
        r=min(rows,key=lambda r:abs(r['seconds']-t));im=Image.open(r['image']).convert('RGB');canvas.paste(im.resize((320,180)),(i*320,28));draw.text((i*320+5,5),f"{r['seconds']:.3f}s",fill='black')
    draw.text((10,230),'AUTOMATIC CANDIDATE - inspect boundaries; not a human ground truth label.',fill='black');canvas.save(path)

def process_job(root,job,output,pipeline_dir,reserve_bytes=100*1024**3):
    import shutil,sqlite3
    root=Path(root).resolve();output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True);source=Path(job['source']).resolve(strict=True);stat=source.stat()
    if (stat.st_size,stat.st_mtime_ns)!=(job['bytes'],job['mtime_ns']):raise ValueError('source changed before postprocessing')
    directory=Path(job.get('output_dir') or root/'runs'/job['id']);run=json.loads((directory/'run.json').read_text())
    if run['status']!='complete':raise ValueError('game splitting has not completed')
    frames=json.loads((directory/'plan.json').read_text())['frames'];rows=json.loads((directory/'coarse_reads.json').read_text());originals=json.loads((directory/'exports.json').read_text())
    score_source=directory/('all_reads.json' if (directory/'all_reads.json').is_file() else 'coarse_reads.json')
    score_rows=sorted(json.loads(score_source.read_text()),key=lambda r:r['seconds'])
    if len(originals)!=len(frames) or any(not Path(r[k]).is_file() for r in originals for k in ('clip_path','thumbnail_path')):raise ValueError('baseline exports missing or incomplete')
    identity=dict(job_id=job['id'],source=job['source'],size=job['bytes'],mtime_ns=job['mtime_ns'],source_sha256=run['source_sha256'],plan_sha256=digest(directory/'plan.json'),reads_sha256=digest(directory/'coarse_reads.json'),score_source=str(score_source),all_scores_sha256=digest(score_source),post_code_sha256=code_hash(Path(__file__).parent))
    journal=output/'run.json'
    if journal.exists():
        previous=json.loads(journal.read_text())
        if previous['identity']!=identity:raise ValueError('postprocess source/code identity changed; use a new version output')
        if previous.get('status')=='complete':
            data=json.loads((output/'segments.json').read_text())
            for s in data:
                if not s['reused_original'] and s.get('receipt'):
                    for path,sha in (('clip_path','clip_sha256'),('thumbnail_path','thumbnail_sha256')):
                        if digest(s[path])!=s['receipt'][sha]:raise ValueError('completed postprocess export hash mismatch')
            return previous
    state=dict(identity=identity,status='running',phase='analysis',title=job['title']);atomic(journal,state)
    checked=[verify(c,rows,frames) for c in candidates(rows,frames)];atomic(output/'candidates.json',checked)
    sys.path.insert(0,pipeline_dir);import media
    adjusted=frames;breaks=[];changed=set();key_index=None
    for candidate in checked:
        if not candidate['auto_eligible']:continue
        if key_index is None:key_index=media.keyframe_index(source)
        pts=[k['pts'] for k in key_index];x=candidate['previous_game_end_seconds'];y=candidate['next_game_start_seconds'];ix=bisect.bisect_left(pts,x);iy=bisect.bisect_right(pts,y)-1
        if ix>=len(pts) or iy<0:candidate.update(auto_eligible=False,review_reasons=['missing_safe_keyframe']);continue
        x,y=pts[ix],pts[iy]
        try:adjusted=adjust_frames(adjusted,candidate['segment_index'],x,y)
        except ValueError:candidate.update(auto_eligible=False,review_reasons=['keyframe_snap_is_unsafe']);continue
        i=candidate['segment_index']-1;changed.update((i,i+1));breaks.append(dict(start_seconds=x,end_seconds=y,after_local_game=i+1,reason='arena_pause_and_single_frame_score_increment',boundary_margin='5s postroll and20s resume preroll before keyframe snapping'))
    def budget_check():
        with sqlite3.connect((root/'queue.sqlite').as_uri()+'?mode=ro',uri=True) as c:
            reserved=c.execute("SELECT COALESCE(SUM(reserved_bytes+COALESCE(post_reserved_bytes,0)),0) FROM jobs WHERE id!=?",(job['id'],)).fetchone()[0]+c.execute('SELECT COALESCE(SUM(bytes),0) FROM disk_reservations').fetchone()[0]
        if shutil.disk_usage(output).free-reserved<reserve_bytes+2*stat.st_size:raise OSError('insufficient space after other job reservations')
    if breaks:budget_check()
    state.update(phase='export',candidates=len(checked),separated=len(breaks),needs_review=sum(not c['auto_eligible'] for c in checked));atomic(journal,state)
    segments=export_segments(source,adjusted,breaks,originals,changed,output,media,root,run['source_sha256'],budget_check=budget_check,key_index=key_index) if breaks else [dict(kind='game',frame_number=f['frame_number'],frame_score=f.get('frame_score'),start_seconds=f.get('actual_start_seconds',f['start_seconds']),end_seconds=f.get('actual_end_seconds',f['end_seconds']),clip_path=r['clip_path'],thumbnail_path=r['thumbnail_path'],reused_original=True,receipt=r) for f,r in zip(frames,originals)]
    if (source.stat().st_size,source.stat().st_mtime_ns)!=(stat.st_size,stat.st_mtime_ns):raise ValueError('source changed during postprocessing')
    for segment in segments:
        for field in ('output_video_first_pts','source_time_mapping','encoded_source_end_seconds','packet_tail_overshoot_seconds'):segment[field]=(segment.get('receipt') or {}).get(field)
    atomic(output/'segments.json',segments);atomic(output/'candidates.json',checked);atomic(output/'plan.json',dict(games=adjusted,intermissions=breaks))
    for name,kind in (('games.csv','game'),('intermissions.csv','intermission')):
        fields=['frame_number','frame_score','start_seconds','end_seconds','clip_path','reused_original','output_video_first_pts','source_time_mapping','encoded_source_end_seconds','packet_tail_overshoot_seconds']
        with (output/name).open('w',newline='') as file:
            writer=csv.DictWriter(file,fieldnames=fields);writer.writeheader();writer.writerows({k:s.get(k) for k in fields} for s in segments if s['kind']==kind)
    score_fields=['seconds','left','right','best_of','points_left','points_right','confidence','raw_counter','profile','table_visible','rack_score']
    with (output/'scoreboard.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=score_fields);writer.writeheader();writer.writerows({k:r.get(k) for k in score_fields} for r in score_rows)
    for i,c in enumerate(checked):montage(rows,c,output/f'evidence-{i+1:03d}.jpg')
    state.update(status='complete',phase='complete',games=len(frames),intermission_seconds=sum(b['end_seconds']-b['start_seconds'] for b in breaks),intermission_media_exported=False,score_observations=len(score_rows),valid_score_observations=sum(r.get('left') is not None and r.get('right') is not None for r in score_rows));atomic(journal,state);return state

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--spec',required=True);a=p.parse_args();spec=json.loads(Path(a.spec).read_text());result=process_job(spec['root'],spec['job'],spec['output'],spec['pipeline_dir'],spec.get('reserve_bytes',100*1024**3));print(json.dumps(result,ensure_ascii=False))
