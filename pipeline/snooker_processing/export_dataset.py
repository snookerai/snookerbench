#!/usr/bin/env python3
"""Write training indices from verified final manifests, without copying videos."""
import argparse,csv,json,sqlite3
from pathlib import Path


def write_csv(path,fields,rows):
    path=Path(path);temp=path.with_suffix('.csv.tmp')
    with temp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    temp.replace(path)


def export(run):
    run=Path(run).resolve();verification=json.loads((run/'verification.json').read_text())
    if verification.get('status')!='verified':raise ValueError('refusing to publish an unverified run')
    snapshot=json.loads((run/'human_snapshot.json').read_text());jobs={j['id']:j for j in snapshot['jobs']}
    with sqlite3.connect((run/'queue.sqlite').as_uri()+'?mode=ro',uri=True) as c:states=list(c.execute('SELECT id,status FROM jobs ORDER BY position'))
    if not states or any(s!='complete' for _,s in states):raise ValueError('all selected jobs must be complete')
    clips=[];removed=[];retained=[];feedback=[]
    for jid,_ in states:
        job=jobs[jid];base=dict(job_id=jid,title=job['title'],source=job['source'])
        path=run/'runs'/jid;analysis=json.loads((path/'analysis.json').read_text());segments=json.loads((path/'segments.json').read_text())
        for segment in segments:
            if not Path(segment['clip_path']).is_file():raise FileNotFoundError(segment['clip_path'])
            clips.append(dict(base,**{k:segment.get(k) for k in ('frame_number','part','segment_id','start_seconds','end_seconds','clip_path','thumbnail_path','reused_media')},duration_seconds=round(segment['end_seconds']-segment['start_seconds'],6),source_sha256=segment['receipt']['identity']['source_sha256']))
        removed.extend(dict(base,**e,duration_seconds=round(e['end_seconds']-e['start_seconds'],6)) for e in analysis['exclusions'])
        retained.extend(dict(base,**{k:e.get(k) for k in ('start_seconds','end_seconds','disposition')},reason=';'.join(e['review_reasons'])) for e in analysis['candidates'] if not e['auto_eligible'])
    for review in snapshot['reviews']:
        if review['job_id'] not in {j for j,_ in states}:continue
        feedback.extend(dict(job_id=review['job_id'],revision=review['revision'],**item) for item in review['items'])
    write_csv(run/'dataset_manifest.csv',['job_id','title','source','source_sha256','frame_number','part','segment_id','start_seconds','end_seconds','duration_seconds','clip_path','thumbnail_path','reused_media'],clips)
    write_csv(run/'removed_pauses.csv',['job_id','title','source','start_seconds','end_seconds','duration_seconds'],removed)
    write_csv(run/'retained_candidates.csv',['job_id','title','source','start_seconds','end_seconds','disposition','reason'],retained)
    write_csv(run/'human_feedback.csv',['job_id','revision','id','decision','start_seconds','end_seconds','note','actor','updated_at'],feedback)
    result=dict(source_videos=len(states),clips=len(clips),removed_pauses=len(removed),retained_candidates=len(retained),human_records=len(feedback),removed_hours=round(sum(r['duration_seconds'] for r in removed)/3600,3),index=str(run/'dataset_manifest.csv'))
    (run/'dataset_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result,ensure_ascii=False))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);a=p.parse_args();export(a.run)
