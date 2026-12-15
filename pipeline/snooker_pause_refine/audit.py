"""Snapshot human pause feedback and explain legacy candidate rejection. Read-only inputs."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import sys


def load(path):
    return json.loads(Path(path).read_text())


def snapshot(root, output):
    root = Path(root).resolve();output = Path(output).resolve();output.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect((root / 'queue.sqlite').as_uri() + '?mode=ro', uri=True) as c:
        c.row_factory = sqlite3.Row;jobs = {r['id']: dict(r) for r in c.execute('SELECT * FROM jobs ORDER BY position')}
    with sqlite3.connect((root / 'manual.sqlite').as_uri() + '?mode=ro', uri=True) as c:
        c.row_factory = sqlite3.Row
        reviews = [dict(r) for r in c.execute('SELECT * FROM pause_reviews ORDER BY updated_at')]
    config=load(root/'config.json')
    sys.path.insert(0,str(config.get('postprocess_dir') or root/'post_releases/v6/snooker_intermission'))
    from pause_rules import _runs
    cases = [];controls = []
    for review in reviews:
        review['items'] = json.loads(review.pop('payload'));job = jobs[review['job_id']]
        base = Path(job['output_dir']);rows = load(base / 'coarse_reads.json');frames = load(base / 'plan.json')['frames']
        flags = dict(no_table=lambda r: r.get('table_visible') is False,
                     score_missing=lambda r: r.get('left') is None or r.get('right') is None,
                     zero_rack=lambda r: r.get('points_left') == 0 and r.get('points_right') == 0 and (r.get('rack_score') or 0) >= .7)
        runs = [(kind, g) for kind, f in flags.items() for g in _runs(rows, f, 180, 20)]
        for item in review['items']:
            if item['decision'] not in ('rest', 'not_rest'):
                continue
            a, b = item['start_seconds'], item['end_seconds'];details = []
            for kind, group in runs:
                x, y = group[0]['seconds'], group[-1]['seconds']
                if max(a, x) >= min(b, y):
                    continue
                index = max(i for i, f in enumerate(frames) if f.get('actual_start_seconds', f['start_seconds']) <= x) if any(f.get('actual_start_seconds', f['start_seconds']) <= x for f in frames) else 0
                frame_end = frames[index].get('actual_end_seconds', frames[index]['end_seconds'])
                details.append(dict(kind=kind, start=x, end=y, frame_number=frames[index]['frame_number'],
                                    rejected_before_verification=x < 60 or y >= frame_end or y - x > 2400,
                                    crosses_old_game_end=y >= frame_end, old_game_end=frame_end))
            times = [max(0, a - 30), a + (b-a)*.15, (a+b)/2, a+(b-a)*.85, min(job['duration'], b+30)]
            samples = [min(rows, key=lambda r: abs(r['seconds']-t)) for t in times]
            cases.append(dict(job_id=job['id'], title=job['title'], cohort='qualifier' if 'qualif' in job['title'].lower() else 'main',
                              item=item, source_revision=review['revision'], legacy_runs=details, samples=samples,
                              affected_frames=[f['frame_number'] for f in frames if max(a,f.get('actual_start_seconds',f['start_seconds'])) < min(b,f.get('actual_end_seconds',f['end_seconds']))]))
        # These are automatic live-play controls, not human labels or evaluation GT.
        eligible=[r for r in rows if r.get('table_visible') and type(r.get('left')) is int and type(r.get('right')) is int
                  and ((r.get('points_left') or 0)>0 or (r.get('points_right') or 0)>0)
                  and not any(i['decision']=='rest' and i['start_seconds']-30<=r['seconds']<=i['end_seconds']+30 for i in review['items'])]
        if eligible:
            controls.extend(dict(job_id=job['id'], title=job['title'], cohort='qualifier' if 'qualif' in job['title'].lower() else 'main',
                                 origin='automatic_live_control_not_gt', **eligible[round((len(eligible)-1)*fraction)]) for fraction in [i/19 for i in range(20)])
    data=dict(created_at=datetime.now(timezone.utc).isoformat(), root=str(root), reviews=reviews, jobs=list(jobs.values()), cases=cases, controls=controls)
    frozen=output/'human_snapshot.json'
    if frozen.exists():raise FileExistsError('use a fresh snapshot directory')
    frozen.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    from PIL import Image,ImageDraw
    sheets=[]
    for i,case in enumerate(cases,1):
        canvas=Image.new('RGB',(1600,225),'white');draw=ImageDraw.Draw(canvas)
        draw.text((5,3),f"{i} {case['item']['decision']} {case['title']}",fill='black')
        for j,row in enumerate(case['samples']):
            with Image.open(row['image']) as im:
                im=im.convert('RGB');im.thumbnail((320,180));canvas.paste(im,(j*320,43))
            draw.text((j*320+3,24),f"{row['seconds']:.1f}s",fill='black')
        path=output/f'case-{i:02d}.jpg';canvas.save(path);sheets.append(path.name)
    print(json.dumps(dict(snapshot=str(frozen),sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(),videos=len(reviews),
                         rest=sum(c['item']['decision']=='rest' for c in cases),not_rest=sum(c['item']['decision']=='not_rest' for c in cases),sheets=sheets),ensure_ascii=False))
    return data


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--output',required=True);a=p.parse_args();snapshot(a.root,a.output)
