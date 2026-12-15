#!/usr/bin/env python3
"""Two full-session PySceneDetect pilots, with provenance and output verification."""
import csv
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

# Workspace with state/wst.sqlite3 and origin_videos/; outputs go to clip_videos/ and logs/.
ROOT = Path(os.environ.get('SNOOKER_WORKSPACE', '.')).resolve()
PYTHON = os.environ.get('SNOOKER_DINOV3_PYTHON', sys.executable)
PIPELINE = Path(__file__).resolve().parent.parent / 'snooker_scene_detect' / 'scene_pipeline.py'
# Pilot videos as category:video_id pairs from state/wst.sqlite3, e.g.
# SNOOKER_PILOT_TARGETS='qualifying:<video_id>,main_draw:<video_id>'
TARGETS = [tuple(item.split(':', 1)) for item in os.environ.get('SNOOKER_PILOT_TARGETS', '').split(',') if item]

def write_json(path, payload):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)

def probe(path):
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries',
        'format=duration:stream=codec_type,width,height,avg_frame_rate', '-of', 'json', str(path)],
        check=True, capture_output=True, text=True)
    return json.loads(r.stdout)

def verify_clip(task):
    scene, output, source = task
    clip = output / 'clips' / f"scene-{int(scene['Scene Number']):04d}.mkv"
    p = probe(clip)
    types = {s['codec_type'] for s in p['streams']}
    assert {'video', 'audio'} <= types, str(clip)
    start, end = float(scene['Start Time (seconds)']), float(scene['End Time (seconds)'])
    duration = float(p['format']['duration'])
    assert abs(duration - (end - start)) <= .35, (str(clip), duration, end-start)
    return {'source_video_id': source['video_id'], 'source_title': source['title'],
            'source_page_url': source['page_url'], 'source_sha256': source['sha256'],
            'source_path': source['output_path'], 'scene': clip.stem,
            'start_frame_1based': scene['Start Frame'], 'end_frame_inclusive': scene['End Frame'],
            'source_start_seconds': start, 'source_end_seconds': end,
            'clip_duration_seconds': duration, 'clip_path': str(clip), 'clip_bytes': clip.stat().st_size}

def main():
    env = os.environ.copy()
    env['PATH'] = str(ROOT / 'scripts/runtime') + ':' + env.get('PATH', '')
    env['OPENBLAS_NUM_THREADS'] = '1'
    env['OMP_NUM_THREADS'] = '2'
    c = sqlite3.connect(f'file:{ROOT / "state/wst.sqlite3"}?mode=ro', uri=True)
    c.row_factory = sqlite3.Row
    summary = {'started_at': datetime.now(timezone.utc).isoformat(), 'phase': 'running',
               'pipeline_sha256': hashlib.sha256(PIPELINE.read_bytes()).hexdigest(),
               'scenedetect_version': '0.7.1', 'split_mode': 'accurate',
               'encoder': 'h264_nvenc', 'settings': {'adaptive_threshold': 2.0,
               'min_content_val': 10.0, 'min_scene_len_seconds': 2, 'downscale': 2}, 'videos': []}
    for category, video_id in TARGETS:
        source = dict(c.execute('SELECT * FROM videos WHERE video_id=?', (video_id,)).fetchone())
        video = Path(source['output_path'])
        output = ROOT / 'clip_videos' / category / video.parent.name
        output.mkdir(parents=True, exist_ok=True)
        entry = {'category': category, 'video_id': video_id, 'title': source['title'],
                 'source': str(video), 'output': str(output), 'phase': 'processing'}
        summary['videos'].append(entry)
        write_json(ROOT / 'logs/scene-pilot-summary.json', summary)
        write_json(output / 'source.json', {k:source[k] for k in
            ('video_id', 'title', 'page_url', 'output_path', 'sha256', 'actual_duration')})
        print(f"START {category}: {source['title']}", flush=True)
        command = [PYTHON, '-u', str(PIPELINE), '--input', str(video), '--output',
                   str(output), '--workers', '2', '--split-mode', 'accurate']
        subprocess.run(command, check=True, env=env)
        with (output / 'scenes.csv').open(newline='') as f:
            next(f)
            scenes = list(csv.DictReader(f))
        assert scenes and abs(float(scenes[0]['Start Time (seconds)'])) < .001
        for a,b in zip(scenes, scenes[1:]):
            assert abs(float(a['End Time (seconds)']) - float(b['Start Time (seconds)'])) < .002
        original_duration = float(probe(video)['format']['duration'])
        assert abs(float(scenes[-1]['End Time (seconds)']) - original_duration) < .15
        with ThreadPoolExecutor(max_workers=4) as pool:
            rows = list(pool.map(verify_clip, [(s, output, source) for s in scenes]))
        manifest = output / 'clips_index.csv'
        with manifest.with_suffix('.tmp').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        manifest.with_suffix('.tmp').replace(manifest)
        entry.update(phase='complete', clip_count=len(rows), source_seconds=original_duration,
            clips_bytes=sum(r['clip_bytes'] for r in rows), manifest=str(manifest),
            min_clip_seconds=min(r['clip_duration_seconds'] for r in rows),
            max_clip_seconds=max(r['clip_duration_seconds'] for r in rows))
        print(json.dumps(entry, ensure_ascii=False), flush=True)
        write_json(ROOT / 'logs/scene-pilot-summary.json', summary)
    summary.update(phase='complete', finished_at=datetime.now(timezone.utc).isoformat())
    write_json(ROOT / 'logs/scene-pilot-summary.json', summary)
    print('PILOT_COMPLETE', flush=True)

if __name__ == '__main__':
    main()
