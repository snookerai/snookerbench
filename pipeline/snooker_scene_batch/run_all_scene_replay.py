#!/usr/bin/env python3
"""Resumable full-inventory scene splitting and replay-bumper screening."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

# Workspace with state/wst.sqlite3, origin_videos/ and logs/; tools come from this repository's pipeline/.
ROOT = Path(os.environ.get('SNOOKER_WORKSPACE', '.')).resolve()
PIPELINE_DIR = Path(__file__).resolve().parent.parent
PYTHON = os.environ.get('SNOOKER_DINOV3_PYTHON', sys.executable)
SNAPSHOT = PIPELINE_DIR / 'snooker_replay_detector'
sys.path[:0] = [str(SNAPSHOT), str(Path(__file__).resolve().parent)]
from snooker_replay_detector.video_scanner import load_templates, scan_video, write_evidence_frame
from snooker_replay_detector.pipeline import build_label_row, write_label_csv
from titles import parse_video_title
from run_scene_pilot import verify_clip, probe, write_json, PIPELINE

THRESHOLD = .001
TEMPLATES = [SNAPSHOT / 'assets' / f'replay-template-{i:02d}.png' for i in (1, 2)]
RESERVE = 80 * 1024**3

def now():
    return datetime.now(timezone.utc).isoformat()

def signature(path):
    st = Path(path).stat()
    return [st.st_size, st.st_mtime_ns]

def engine_fingerprint():
    h = hashlib.sha256()
    for path in sorted(SNAPSHOT.rglob('*.py')) + TEMPLATES + [PIPELINE,Path(__file__),Path(__file__).with_name('run_scene_pilot.py')]:
        h.update(path.name.encode())
        h.update(path.read_bytes())
    h.update(b'normalized-mse=0.001;frame-tolerance=3;wrapper-v1')
    return h.hexdigest()

def load_inventory():
    with sqlite3.connect(f'file:{ROOT / "state/wst.sqlite3"}?mode=ro', uri=True) as c:
        c.row_factory = sqlite3.Row
        rows = [dict(r) for r in c.execute('SELECT * FROM videos ORDER BY title')]
    origin = ROOT / 'origin_videos'
    actual = {p.resolve() for p in origin.rglob('*') if p.suffix.lower() in {'.mp4','.mkv','.mov','.webm'} and p.is_file()}
    expected = {Path(r['output_path']).resolve() for r in rows}
    if actual != expected or len(expected) != len(rows):
        raise ValueError('Database/origin media inventory mismatch; resolve before batch processing')
    for r in rows:
        assert Path(r['output_path']).is_file()
        g = parse_video_title(r['title'])
        category = {'Qualifying':'qualifying','Main Draw':'main_draw',
                    'Winning Interviews':'interviews','Judgement Day':'judgement_day',
                    'Historical':'historical'}.get(g.category, 'other')
        r['output'] = ROOT / 'clip_videos' / category / Path(r['output_path']).parent.name
        r['category'] = category
    # Reuse the two completed pilots first, then process the remaining inventory.
    return sorted(rows, key=lambda r: (not (r['output'] / 'clips_index.csv').exists(), r['actual_duration'], r['video_id']))

def disk_guard(source):
    free = shutil.disk_usage(ROOT).free
    required = RESERVE + 3 * Path(source).stat().st_size
    if free < required:
        raise OSError(f'LOW_DISK: free={free}, required={required}; resume after adding space')

def cached_row(cache, clip, fingerprint):
    try:
        item = json.loads(cache.read_text())
        if (item['signature'] == signature(clip) and item['engine'] == fingerprint
                and item['row']['status'] != 'failed'
                and (not item['row']['evidence_path'] or Path(item['row']['evidence_path']).is_file())):
            return item['row']
    except (OSError, ValueError, KeyError):
        pass
    return None

def replay_one(row, output, templates, fingerprint, fps):
    clip = Path(row['clip_path'])
    replay = output / 'replay_detection/mse_v1'
    cache = replay / 'checkpoints' / (clip.stem + '.json')
    hit = cached_row(cache, clip, fingerprint)
    if hit is not None:
        return hit
    error = None
    for attempt in range(3):
        try:
            result = scan_video(clip, templates, threshold=THRESHOLD)
            expected = round((float(row['source_end_seconds']) - float(row['source_start_seconds'])) * fps)
            if abs(result.frames_checked - expected) > 3:
                raise ValueError(f'Incomplete frame scan: decoded {result.frames_checked}, expected about {expected}')
            evidence = ''
            if result.matched:
                evidence = write_evidence_frame(clip, result.frame_index,
                    replay / 'evidence' / f'{clip.stem}-frame-{result.frame_index:06d}.jpg')
            label = build_label_row(clip, result, evidence)
            write_json(cache, {'engine':fingerprint, 'signature':signature(clip), 'row':label, 'finished_at':now()})
            return label
        except Exception as exc:
            error = exc
            if attempt < 2:
                time.sleep(attempt + 1)
    raise RuntimeError(f'{clip.name}: {error}')

def process_video(source, templates, fingerprint, update):
    output = source['output']
    output.mkdir(parents=True, exist_ok=True)
    video = Path(source['output_path'])
    source_sig = signature(video)
    source_json = output / 'source.json'
    if source_json.exists():
        previous = json.loads(source_json.read_text())
        if previous['video_id'] != source['video_id'] or previous['sha256'] != source['sha256']:
            raise ValueError('Existing output belongs to a different source')
        if previous.get('signature',source_sig) != source_sig:
            raise ValueError('Source media changed since processing; inspect outputs before reuse')
    write_json(source_json, {**{k:source[k] for k in ('video_id','title','page_url','sha256','output_path','actual_duration')},'signature':source_sig})
    marker = output / 'batch_complete.json'
    if marker.exists():
        m = json.loads(marker.read_text())
        if m.get('engine') == fingerprint and m.get('source_signature') == source_sig:
            with (output / 'clips_index.csv').open() as f:
                existing = list(csv.DictReader(f))
            if len(existing) == m['clips'] and all(Path(r['clip_path']).is_file() and
                    Path(r['clip_path']).stat().st_size == int(r['clip_bytes']) for r in existing):
                replay = output / 'replay_detection/mse_v1'
                if all(cached_row(replay/'checkpoints'/(r['scene']+'.json'), Path(r['clip_path']), fingerprint) is not None for r in existing):
                    return m
    disk_guard(video)
    update('detecting_or_splitting')
    env = os.environ.copy()
    env['PATH'] = str(ROOT / 'scripts/runtime') + ':' + env.get('PATH','')
    env['OMP_NUM_THREADS'] = '2'
    env['OPENBLAS_NUM_THREADS'] = '1'
    # The pilot's manifest certifies prior clip validation; otherwise run resumable splitting.
    reuse = False
    if (output / 'clips_index.csv').exists():
        with (output / 'clips_index.csv').open() as f:
            previous_clips = list(csv.DictReader(f))
        reuse = bool(previous_clips) and all(Path(r['clip_path']).is_file() and
            Path(r['clip_path']).stat().st_size == int(r['clip_bytes']) for r in previous_clips)
    if not reuse:
        with (output / 'pipeline.log').open('a') as log:
            subprocess.run([PYTHON,'-u',str(PIPELINE),'--input',str(video),'--output',str(output),
                            '--workers','2','--split-mode','accurate'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    with (output / 'scenes.csv').open() as f:
        next(f)
        scenes = list(csv.DictReader(f))
    metadata = probe(video)
    stream = next(s for s in metadata['streams'] if s['codec_type']=='video')
    n,d = stream['avg_frame_rate'].split('/')
    fps = float(n)/float(d)
    duration = float(metadata['format']['duration'])
    assert scenes and float(scenes[0]['Start Time (seconds)']) == 0
    assert abs(float(scenes[-1]['End Time (seconds)']) - duration) < .15
    assert all(abs(float(a['End Time (seconds)'])-float(b['Start Time (seconds)'])) < .002 for a,b in zip(scenes,scenes[1:]))
    update('verifying_clips',total_clips=len(scenes))
    with ThreadPoolExecutor(max_workers=4) as pool:
        manifest = list(pool.map(verify_clip,[(s,output,source) for s in scenes]))
    path = output / 'clips_index.csv'
    with path.with_suffix('.tmp').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(manifest[0])); writer.writeheader(); writer.writerows(manifest)
    path.with_suffix('.tmp').replace(path)
    replay = output / 'replay_detection/mse_v1'
    (replay / 'checkpoints').mkdir(parents=True,exist_ok=True)
    labels, errors = [], []
    update('replay_scanning',total_clips=len(manifest),scanned_clips=0)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures={pool.submit(replay_one,r,output,templates,fingerprint,fps):r for r in manifest}
        for future in as_completed(futures):
            try:
                labels.append(future.result())
            except Exception as exc:
                errors.append(str(exc))
            update('replay_scanning',total_clips=len(manifest),scanned_clips=len(labels),failed_clips=len(errors))
    labels.sort(key=lambda r:r['scene'])
    write_label_csv(labels,replay/'replay_labels.csv')
    result={'video_id':source['video_id'],'title':source['title'],'output':str(output),'engine':fingerprint,
        'source_signature':source_sig,'clips':len(manifest),'scanned':len(labels),'failed':len(errors),
        'replay_hits':sum(r['status']=='matched' for r in labels),'threshold':THRESHOLD,
        'templates':[str(p) for p in TEMPLATES], 'finished_at':now(), 'errors':errors,
        'interpretation':'matched=replay bumper detected; not_matched=no matching bumper, not proof of no replay',
        'template_domain':'2026; historical/different broadcast packaging needs review'}
    write_json(replay/'summary.json',result)
    if errors:
        raise RuntimeError(f'{len(errors)} replay scans failed; successful clips checkpointed')
    write_json(marker,result)
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    rows=load_inventory()
    fingerprint=engine_fingerprint()
    if args.dry_run:
        print(json.dumps({'videos':len(rows),'hours':sum(r['actual_duration'] for r in rows)/3600,
            'free_gib':shutil.disk_usage(ROOT).free/1024**3,'reserve_gib':80,
            'engine':fingerprint,'first_titles':[r['title'] for r in rows[:3]]},ensure_ascii=False,indent=2))
        return
    lock=(ROOT/'state/scene-replay-batch.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    import cv2
    cv2.setNumThreads(1)
    templates=load_templates(TEMPLATES)
    state={'started_at':now(),'phase':'running','total_videos':len(rows),'completed':{},'failed':{},'current':None,'engine':fingerprint}
    state_path=ROOT/'logs/scene-replay-batch-state.json'
    for source in rows:
        state['current']={'video_id':source['video_id'],'title':source['title']}
        def update(phase,**details):
            state['current']={'video_id':source['video_id'],'title':source['title'],'phase':phase,**details}
            state['updated_at']=now()
            write_json(state_path,state)
        print(now(),'START',source['video_id'],source['title'],flush=True)
        for attempt in range(2):
            try:
                result=process_video(source,templates,fingerprint,update)
                state['completed'][source['video_id']]=result
                print(now(),'COMPLETE',source['video_id'],result['clips'],'clips',result['replay_hits'],'hits',flush=True)
                break
            except Exception as exc:
                print(now(),'ERROR',source['video_id'],str(exc),flush=True)
                if 'LOW_DISK' in str(exc):
                    state.update(phase='paused_low_disk',error=str(exc),updated_at=now())
                    write_json(state_path,state)
                    return 2
                if attempt == 1:
                    state['failed'][source['video_id']]=str(exc)
        write_json(state_path,state)
    state.update(phase='complete' if not state['failed'] else 'complete_with_errors',current=None,finished_at=now())
    write_json(state_path,state)
    text=['# 全量切片与回放检测汇总','',f"状态：{state['phase']}",f"完成视频：{len(state['completed'])}/{len(rows)}",
          f"失败视频：{len(state['failed'])}",'',json.dumps(state['failed'],ensure_ascii=False,indent=2)]
    (ROOT/'logs/scene-replay-batch-summary.md').write_text('\n'.join(text)+'\n')
    return 0 if not state['failed'] else 1

if __name__=='__main__':
    sys.exit(main())
