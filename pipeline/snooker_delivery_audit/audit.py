"""Read-only delivery audit. Does not re-decode/hash whole media or alter labels."""
import argparse
from collections import Counter
import csv
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
import sqlite3


def hash_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()


def load(path):return json.loads(Path(path).read_text())

def require(value,message):
    if not value:raise ValueError(message)


def interval(row,duration):
    a,b=row['start_seconds'],row['end_seconds']
    require(type(a) in (int,float) and type(b) in (int,float) and math.isfinite(a) and math.isfinite(b) and 0<=a<b<=duration+.2,'invalid source-time interval')
    return a,b


def csv_rows(path):
    with Path(path).open(newline='') as f:return list(csv.DictReader(f))


def check_interval_csv(path,rows,require_scores=False):
    records=csv_rows(path);require(len(records)==len(rows),'interval CSV row count differs: '+Path(path).name)
    for record,row in zip(records,rows):
        require(int(record['frame_number'])==row['frame_number'],'interval CSV frame number differs')
        for key in ('start_seconds','end_seconds'):require(abs(float(record[key])-row[key])<1e-6,'interval CSV time differs')
        if require_scores:require(record['frame_score']==('' if row.get('frame_score') is None else str(row['frame_score'])),'game CSV starting score differs')


def audit_job(job):
    result=dict(id=job['id'],title=job.get('title',job['id']),ok=False)
    try:
        source=Path(job['source']);stat=source.stat();require((stat.st_size,stat.st_mtime_ns)==(job['bytes'],job['mtime_ns']),'source metadata changed')
        base=Path(job['output_dir']);post=Path(job['post_output']);run=load(base/'run.json');state=load(post/'run.json');plan=load(base/'plan.json')['frames'];segments=load(post/'segments.json')
        require(run['status']=='complete' and state['status']=='complete','run not complete')
        require(load(base/'score_history.json').get('valid') is True,'score continuity not confirmed')
        identity=state['identity'];require(identity['source_sha256']==run['source_sha256'] and (identity['size'],identity['mtime_ns'])==(job['bytes'],job['mtime_ns']),'post source identity differs')
        scores=Path(identity['score_source']);require(hash_file(scores)==identity['all_scores_sha256'],'score source hash changed')
        reads=sorted(load(scores),key=lambda r:r['seconds']);records=csv_rows(post/'scoreboard.csv');require(len(records)==len(reads),'score CSV lost observations')
        for record,row in zip(records,reads):
            require(abs(float(record['seconds'])-row['seconds'])<1e-6,'score timestamp differs')
            for key in ('left','right','points_left','points_right','best_of'):
                require((record.get(key) or '')==('' if row.get(key) is None else str(row[key])),'score value differs: '+key)
        games=[s for s in segments if s['kind']=='game'];pauses=[s for s in segments if s['kind']=='intermission'];require(len(games)==len(plan)==state['games'],'game count differs')
        require(len(pauses)==state['separated'] and state.get('intermission_media_exported') is False,'pause count/export policy differs')
        require(not (post/'breaks'/'clips').exists(),'unexpected intermission media directory')
        spans=sorted(((*interval(s,job['duration']),s['kind']) for s in segments))
        for left,right in zip(spans,spans[1:]):require(left[1]<=right[0]+1e-6,'game/pause intervals overlap')
        for s in games:
            receipt=s['receipt'];require(receipt['identity']['source_sha256']==run['source_sha256'],'clip source identity differs')
            for key in ('clip_path','thumbnail_path'):
                p=Path(s[key]);require(p.is_file() and p.stat().st_size>0,'missing export: '+str(p));require(str(p)==receipt[key],'receipt path differs')
            if 'has_audio' in run.get('media',{}):require(receipt['media']['has_audio']==run['media']['has_audio'],'audio not preserved')
            if receipt['identity'].get('encoder')=='copy':require(receipt.get('first_decoded_frame_md5')==receipt.get('source_reference_frame_md5') and receipt.get('first_decoded_frame_md5'),'copy first frame receipt mismatch')
        for s in pauses:require(s.get('timestamps_only') is True and s.get('clip_path') is None and s.get('receipt') is None,'pause was exported or lacks timestamp-only marker')
        check_interval_csv(post/'games.csv',games,job.get('require_arena_cores',False));check_interval_csv(post/'intermissions.csv',pauses)
        candidates=load(post/'candidates.json');uncertain=[c for c in candidates if not c.get('auto_eligible')]
        if job.get('require_arena_cores'):
            require(hash_file(base/'plan.json')==identity['plan_sha256'],'post source plan hash changed')
            for game,frame in zip(games,plan):require(game['frame_number']==frame['frame_number'] and game.get('frame_score')==frame.get('frame_score'),'exported starting score or game identity differs')
            accepted=[c for c in candidates if c.get('auto_eligible')]
            require(len(accepted)==len(pauses),'pause/core evidence count differs')
            coarse_path=base/'coarse_reads.json';require(hash_file(coarse_path)==identity['reads_sha256'],'coarse evidence hash changed')
            coarse=load(coarse_path)
            for pause,candidate in zip(pauses,accepted):
                a,b=interval(dict(start_seconds=candidate['arena_core_start_seconds'],end_seconds=candidate['arena_core_end_seconds']),job['duration'])
                require(b-a>=60 and candidate['start_seconds']<=a and b<=candidate['end_seconds'],'invalid observed arena core')
                require(a+5<=pause['start_seconds']+1e-6 and pause['end_seconds']<=b+1e-6,'pause lies outside observed arena core')
                require(candidate['previous_game_end_seconds']<=pause['start_seconds']+1e-6 and pause['end_seconds']<=candidate['next_game_start_seconds']+1e-6,'pause exceeded planned core trim')
                times=sorted(r['seconds'] for r in coarse if a<=r['seconds']<=b)
                require(len(times)==candidate['arena_core_observations'] and len(times)>=3 and times[0]==a and times[-1]==b,'core observation count or endpoints differ')
                require(all(0<right-left<=20 for left,right in zip(times,times[1:])),'core observation gap exceeds policy')
        affected=sorted({g['frame_number'] for g in games for c in uncertain if max(g['start_seconds'],c['start_seconds'])<min(g['end_seconds'],c['end_seconds'])})
        result.update(ok=True,games=len(games),score_observations=len(reads),intermissions=len(pauses),intermission_seconds=sum(s['end_seconds']-s['start_seconds'] for s in pauses),uncertain_pause_candidates=len(uncertain),games_with_uncertain_pause=affected,opening_needs_review=sum(bool(f.get('needs_review')) for f in plan),source_end_unconfirmed=bool(plan[-1].get('source_end_unconfirmed')),post_output=str(post),review_status='needs_review' if affected or any(f.get('needs_review') for f in plan) else 'automatic_checks_only')
    except (OSError,ValueError,KeyError,TypeError,IndexError) as e:result['error']=str(e)
    return result


def audit_batch(root,require_arena_cores=False):
    root=Path(root).resolve()
    with sqlite3.connect((root/'queue.sqlite').as_uri()+'?mode=ro',uri=True) as c:
        c.row_factory=sqlite3.Row;jobs=[dict(j) for j in c.execute('SELECT * FROM jobs ORDER BY position')]
    results=[]
    for j in jobs:
        if j['status'] in ('complete','already_complete') and j.get('post_status')=='complete':results.append(audit_job(dict(j,require_arena_cores=require_arena_cores)))
    counts=dict(Counter(j['status'] for j in jobs));post=dict(Counter(j.get('post_status') for j in jobs));errors=[r for r in results if not r['ok']]
    return dict(created_at=datetime.now(timezone.utc).isoformat(),scope='Metadata/CSV/existence/receipt audit; no full media hash/decode. Human boundary correctness is not inferred.',arena_core_checks_required=require_arena_cores,total_videos=len(jobs),main_counts=counts,post_counts=post,audited=len(results),metadata_errors=len(errors),all_videos_processed=len(results)==len(jobs) and not errors,results=results)


def publish(root,output,report):
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    (output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);p.add_argument('--output');p.add_argument('--require-arena-cores',action='store_true',help='Require observed-core containment and sampling evidence for separated pauses');a=p.parse_args();root=Path(a.root).resolve();out=Path(a.output) if a.output else root/'diagnostics/delivery-audit';report=audit_batch(root,a.require_arena_cores);publish(root,out,report);print(json.dumps({k:v for k,v in report.items() if k!='results'},ensure_ascii=False,indent=2));return 1 if report['metadata_errors'] else 0

if __name__=='__main__':raise SystemExit(main())
