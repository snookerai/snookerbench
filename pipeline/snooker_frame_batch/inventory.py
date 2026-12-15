#!/usr/bin/env python3
"""Discover stable original match videos; keep exclusion reasons in JSON."""
import argparse,json,re,subprocess,time
from pathlib import Path

# WST titles use both 'A vs B' and 'A v B'; matching only ' vs ' would silently drop full sessions.
MATCHUP=re.compile(r'\s+v(?:s)?\.?\s+')

def is_match_title(name,year):
    name=name.lower()
    return str(year) in name and bool(MATCHUP.search(name)) and not any(x in name for x in ('highlight','interview','preview','press conference'))

def scan(roots,year,min_seconds):
    rows=[];seen=set()
    excluded={'clips','scenedetect','frame_batches','experiments','coarse','refine','code','view_classification'}
    for root in roots:
        for p in sorted(Path(root).resolve(strict=True).rglob('*')):
            if p.suffix.lower() not in ('.mp4','.mkv','.webm','.mov') or not p.is_file() or excluded.intersection(p.parts):continue
            p=p.resolve()
            if p in seen:continue
            seen.add(p);stat=p.stat();name=p.stem.lower();row=dict(source=str(p),title=p.stem,bytes=stat.st_size,mtime_ns=stat.st_mtime_ns)
            if not is_match_title(name,year):row['status']='excluded_title'
            elif time.time()-stat.st_mtime<300:row['status']='unstable_recent_file'
            else:
                try:
                    d=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration:stream=codec_type,codec_name,width,height,start_time','-of','json',str(p)],text=True,timeout=120))
                    videos=[s for s in d['streams'] if s['codec_type']=='video'];row.update(duration=float(d['format']['duration']),video=videos[0] if len(videos)==1 else {})
                    if len(videos)!=1:row['status']='unsupported_streams'
                    elif abs(float(videos[0].get('start_time',0)))>.1:row['status']='unsupported_timestamp_offset'
                    elif row['duration']<min_seconds:row['status']='shorter_than_minimum'
                    elif (p.stat().st_size,p.stat().st_mtime_ns)!=(stat.st_size,stat.st_mtime_ns):row['status']='source_changed'
                    else:row['status']='eligible'
                except (OSError,ValueError,subprocess.SubprocessError) as e:row.update(status='probe_failed',error=str(e))
            rows.append(row)
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('roots',nargs='+');p.add_argument('--output',required=True);p.add_argument('--year',type=int,default=2026);p.add_argument('--min-seconds',type=float,default=3600);a=p.parse_args()
    output=Path(a.output)
    with output.open('x') as f:json.dump(scan(a.roots,a.year,a.min_seconds),f,ensure_ascii=False,indent=2)
