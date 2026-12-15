"""Read-only interval/receipt audit, plus bounded media and HTTP spot checks."""
from policy import is_conservative,settings_for
import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3
import subprocess
from urllib.parse import quote
import urllib.request


def overlap(a,b):
    return max(0,min(a['end_seconds'],b['end_seconds'])-max(a['start_seconds'],b['start_seconds']))


def live_observations(rows,core):
    # Check *all* existing 5s observations, including those between 15s DINO
    # samples. A disagreement needs review, not a claim of a clean removal.
    return [r['seconds'] for r in rows if core['start_seconds']<r['seconds']<core['end_seconds']
            and r.get('table_visible') is True and type(r.get('points_left')) is int
            and type(r.get('points_right')) is int and r['points_left']+r['points_right']>0]


def verify(run,allow_running=False,web=None):
    run=Path(run);cfg=json.loads((run/'config.json').read_text());root=Path(cfg['root'])
    snapshot=json.loads((run/'human_snapshot.json').read_text());jobs={j['id']:j for j in snapshot['jobs']}
    with sqlite3.connect((run/'queue.sqlite').as_uri()+'?mode=ro',uri=True) as c:
        states=dict(c.execute('SELECT id,status FROM jobs'))
    errors=[];cohorts={};examples=[];human=0;negative=0;ocr_disagreements=0
    for jid,state in states.items():
        path=run/'runs'/jid/'analysis.json'
        if not path.exists():continue
        a=json.loads(path.read_text());job=jobs[jid];group=cohorts.setdefault(a['cohort'],Counter())
        observations=json.loads((Path(job['output_dir'])/'coarse_reads.json').read_text())
        visual=json.loads((path.parent/'scores.json').read_text()) if is_conservative(a.get('policy')) else []
        for core in a['candidates']:
            if core['auto_eligible'] and not core['covered_by_human'] and not core['already_removed']:
                live=live_observations(observations,core)
                if is_conservative(a.get('policy')):
                    inside=[v for v in visual if core['start_seconds']<=v['seconds']<=core['end_seconds']]
                    invalid=[v['seconds'] for v in inside if v.get('kind') is None or v.get('kind')=='rack_wait' and
                             (v.get('fresh_red_distance',1)>.03 or not v.get('layout_comparison',{}).get('stable'))]
                    if not inside or invalid or any(y['seconds']-x['seconds']>7.5 for x,y in zip(inside,inside[1:])):
                        errors.append([jid,'pause_visual_evidence_gap',core['start_seconds'],core['end_seconds'],invalid])
                    kinds={v['seconds']:v.get('kind') for v in inside}
                    hard=[t for t in live if kinds.get(t)!='rack_wait' or (core.get('zero_points_fraction') or 0)<.8]
                    if hard:errors.append([jid,'live_metadata_inside_new_pause',core['start_seconds'],core['end_seconds'],hard])
                    ocr_disagreements+=len(live)-len(hard)
                elif live:errors.append([jid,'live_metadata_inside_new_pause',core['start_seconds'],core['end_seconds'],live])
        group['analyzed']+=1;group['new_cores']+=a['auto_accepted'];group['pending']+=len(a['unresolved'])+sum(not c['auto_eligible'] and c.get('disposition')!='kept_short' for c in a['candidates']);group['kept_short']+=a.get('kept_short',0)
        base=json.loads((Path(job['post_output'])/'segments.json').read_text());old=a.get('baseline_games') or [s for s in base if s['kind']=='game']
        games=a['games'];exclusions=a['exclusions']
        for g in games:
            if not 0<=g['start_seconds']<g['end_seconds']<=job['duration']+.01:errors.append([jid,'source_bounds',g['segment_id']])
            if any(overlap(g,e)>.001 for e in exclusions+a['inherited_intermissions']):errors.append([jid,'pause_in_game',g['segment_id']])
        ordered=sorted(games,key=lambda g:g['start_seconds'])
        if any(x['end_seconds']>y['start_seconds']+.001 for x,y in zip(ordered,ordered[1:])):errors.append([jid,'overlapping_games'])
        if len({g['segment_id'] for g in games})!=len(games):errors.append([jid,'duplicate_segment_ids'])
        expected=sum(g['end_seconds']-g['start_seconds'] for g in old)-sum(overlap(g,e) for g in old for e in exclusions)
        actual=sum(g['end_seconds']-g['start_seconds'] for g in games)
        if abs(expected-actual)>.01:errors.append([jid,'coverage_mismatch',expected,actual])
        for e in a['human_intervals']:
            human+=1
            if not is_conservative(a.get('policy')) and any(overlap(g,e)>.001 for g in games):errors.append([jid,'human_rest_not_removed',e])
        if is_conservative(a.get('policy')):
            for e in exclusions:
                if e['end_seconds']-e['start_seconds']<settings_for(a['policy'])['min_safe_seconds']:errors.append([jid,'short_pause_was_removed',e])
            for core in a['candidates']:
                if core['auto_eligible'] and core['end_seconds']>core['observed_end']-settings_for(a['policy'])['end_guard_seconds']+.001:errors.append([jid,'return_guard_missing',core['end_seconds']])
        for e in a['human_negative']:
            negative+=1
            if abs(sum(overlap(g,e) for g in games)-sum(overlap(g,e) for g in old))>.01:errors.append([jid,'human_negative_removed',e])
        if state!='complete':continue
        seg=json.loads((path.parent/'segments.json').read_text());progress=json.loads((path.parent/'export_progress.json').read_text())
        group['complete']+=1;group['clips']+=len(seg);group['encoded']+=progress['encoded'];group['reused']+=progress['reused']
        if len(seg)!=len(games) or progress['exported']!=len(seg):errors.append([jid,'export_count'])
        for s,g in zip(seg,games):
            if (s['start_seconds'],s['end_seconds'],s['frame_number'])!=(g['start_seconds'],g['end_seconds'],g['frame_number']):errors.append([jid,'wrong_export_interval'])
            if not all(Path(s[k]).is_file() for k in ('clip_path','thumbnail_path')):errors.append([jid,'missing_media',s['segment_id']])
            identity=s['receipt']['identity']
            if abs(identity['start']-s['start_seconds'])>.01 or abs(identity['end']-s['end_seconds'])>.01:errors.append([jid,'receipt_interval'])
        if len(examples)<8:
            new=next((s for s in seg if not s.get('reused_media')),None)
            examples.append((jid,new or seg[0]))
    probes=[]
    for jid,s in examples:
        raw=subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration:stream=codec_type,start_time,duration','-of','json',s['clip_path']])
        info=json.loads(raw);container_duration=float(info['format']['duration']);expected=s['end_seconds']-s['start_seconds']
        video=next((x for x in info['streams'] if x['codec_type']=='video'),None)
        duration=float(video['duration']) if video and video.get('duration') not in (None,'N/A') else container_duration
        # Container duration includes audio padding. Reused copy clips may also
        # have a small, explicitly recorded packet tail from the original run.
        tail=s['receipt'].get('packet_tail_overshoot_seconds',0)
        if abs(duration-expected)>max(.12,tail+.1):errors.append([jid,'media_duration',duration,expected])
        if not video:errors.append([jid,'video_stream_missing'])
        row=dict(job_id=jid,segment_id=s['segment_id'],video_duration=duration,container_duration=container_duration,
                 expected=expected,recorded_packet_tail=tail,audio=any(x['codec_type']=='audio' for x in info['streams']))
        if web and Path(s['clip_path']).is_relative_to(root):
            req=urllib.request.Request(web.rstrip('/')+'/'+quote(str(Path(s['clip_path']).relative_to(root))),headers={'Range':'bytes=0-1023'})
            with urllib.request.urlopen(req,timeout=30) as response:
                row['http_status']=response.status;row['range_bytes']=len(response.read(1024))
                if response.status!=206:errors.append([jid,'range_status',response.status])
        probes.append(row)
    with sqlite3.connect((root/'manual.sqlite').as_uri()+'?mode=ro',uri=True) as c:
        current={j:(r,json.loads(p)) for j,r,p in c.execute('SELECT job_id,revision,payload FROM pause_reviews')}
    human_changes=[]
    for review in snapshot['reviews']:
        if current.get(review['job_id'])!=(review['revision'],review['items']):human_changes.append(review['job_id'])
    incomplete={j:s for j,s in states.items() if s!='complete'}
    if incomplete and not allow_running:errors.append(['not_finished',len(incomplete)])
    result=dict(status='verified' if not errors and not incomplete else 'partial' if not errors else 'failed',
                states=dict(Counter(states.values())),cohorts={k:dict(v) for k,v in cohorts.items()},
                human_rest_records=human,human_negative_records=negative,post_snapshot_human_changes=human_changes,
                isolated_ocr_disagreements_with_stable_layout=ocr_disagreements,media_probes=probes,errors=errors)
    (run/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return not errors


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--allow-running',action='store_true');p.add_argument('--web');a=p.parse_args()
    raise SystemExit(0 if verify(a.run,a.allow_running,a.web) else 1)
