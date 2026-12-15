#!/usr/bin/env python3
"""Resumable replay-first segmentation; never imports into the existing board."""
import argparse
import concurrent.futures
import csv
import fcntl
import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import tempfile
import time
import uuid
from fractions import Fraction
from pathlib import Path

from timeline import make_events, partition_timeline, frame_bounds_to_pts, sequential_pair_plan

DEFAULTS = dict(encoder='h264_nvenc', reserve_gb=20, workers=2, chunk_seconds=600,
                threshold=.001, pre_seconds=.5, post_seconds=1., min_pair_seconds=2.,
                max_pair_seconds=45., adaptive_threshold=2., min_content_val=10.,
                min_scene_seconds=2., downscale=2, pairing_strategy='sequential', version=2)


def digest(path):
    sha=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):sha.update(block)
    return sha.hexdigest()


def atomic_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with temp.open('x',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(temp,path)


def require_space(path, reserve_bytes, projected_bytes=0):
    if reserve_bytes<0 or projected_bytes<0:raise ValueError('negative storage estimate')
    path=Path(path)
    while not path.exists():path=path.parent
    free=shutil.disk_usage(path).free
    if free<reserve_bytes+projected_bytes:
        raise OSError(f'insufficient free data-disk space: free={free}, reserve={reserve_bytes}, estimate={projected_bytes}')
    return free


def run_guarded_encoder(command, output, reserve_bytes, *, poll_seconds=.5, headroom_bytes=512*1024**2):
    """Supervise FFmpeg, including concurrent-write headroom, without a stderr pipe deadlock."""
    headroom_bytes=headroom_bytes if reserve_bytes else 0
    require_space(output,reserve_bytes,headroom_bytes)
    with tempfile.TemporaryFile(dir=output) as errors:
        process=subprocess.Popen(command,stdout=subprocess.DEVNULL,stderr=errors)
        try:
            while process.poll() is None:
                require_space(output,reserve_bytes,headroom_bytes)
                time.sleep(poll_seconds)
            require_space(output,reserve_bytes)
            if process.returncode:
                errors.seek(0,os.SEEK_END);errors.seek(max(0,errors.tell()-4000))
                raise RuntimeError(f'encoder exit={process.returncode}: '+errors.read().decode(errors='replace'))
        finally:
            if process.poll() is None:
                process.terminate()
                try:process.wait(timeout=5)
                except subprocess.TimeoutExpired:process.kill();process.wait()


def initialize(source, output, templates, options):
    source=Path(source).resolve(strict=True);output=Path(output).resolve()
    if source.is_relative_to(output):raise ValueError('output must not contain the source video')
    settings=dict(DEFAULTS,**options)
    if (settings['encoder'] not in {'h264_nvenc','libx264'}
            or type(settings['workers']) is not int or not 1<=settings['workers']<=4
            or not math.isfinite(settings['chunk_seconds']) or settings['chunk_seconds']<=0
            or not 0<settings['threshold']<1
            or settings['pairing_strategy'] not in {'sequential','isolated'}
            or not all(math.isfinite(settings[k]) for k in ['min_pair_seconds','max_pair_seconds'])
            or not 0<settings['min_pair_seconds']<settings['max_pair_seconds']):raise ValueError('invalid run configuration')
    require_space(output,int(settings['reserve_gb']*1024**3))
    fingerprint=dict(source_path=str(source),source_bytes=source.stat().st_size,source_sha256=digest(source),
        templates=[dict(path=str(Path(t).resolve(strict=True)),sha256=digest(t)) for t in templates],
        settings=settings,code={name:digest(Path(__file__).with_name(name)) for name in ['pipeline.py','timeline.py']})
    if not templates:raise ValueError('at least one replay template required')
    identity=hashlib.sha256(json.dumps(fingerprint,sort_keys=True).encode()).hexdigest()
    config=dict(fingerprint,identity=identity)
    if (output/'config.json').exists():
        if json.loads((output/'config.json').read_text())!=config:
            raise ValueError('source/templates/code/config changed; choose a new output directory')
    else:
        if output.exists() and any(p.name!='run.lock' for p in output.iterdir()):
            raise ValueError('nonempty output has no configuration; do not overwrite it')
        output.mkdir(parents=True,exist_ok=True);atomic_json(output/'config.json',config)
    for directory in ['scan','normal_detection','clips','thumbnails','receipts','evidence','logs']:
        (output/directory).mkdir(exist_ok=True)
    return config


def probe_media(path, count_frames=False):
    command=['ffprobe','-v','error']
    if count_frames:command+=['-count_frames']
    data=json.loads(subprocess.check_output(command+['-show_entries',
        'stream=codec_type,codec_name,width,height,nb_frames,nb_read_frames,avg_frame_rate:format=duration',
        '-of','json',str(path)],text=True))
    videos=[s for s in data['streams'] if s['codec_type']=='video']
    if len(videos)!=1:raise ValueError('exactly one source video stream required')
    v=videos[0];frames=v.get('nb_read_frames') if count_frames else v.get('nb_frames')
    return dict(frames=int(frames) if frames and frames!='N/A' else None,
        fps=float(Fraction(v['avg_frame_rate'])),width=v['width'],height=v['height'],codec=v['codec_name'],
        has_audio=any(s['codec_type']=='audio' for s in data['streams']),duration=float(data['format']['duration']))


def read_source(source):
    metadata=probe_media(source)
    result=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_packets',
        '-show_entries','packet=pts_time,flags','-of','csv=p=0',str(source)],text=True)
    packets=sorted((float(parts[0]),'D' in parts[1] if len(parts)>1 else False)
                   for line in result.splitlines() if line.strip() for parts in [line.split(',')])
    if not all(math.isfinite(pts) for pts,_ in packets):
        raise ValueError('source must have finite video packet PTS')
    if metadata['frames'] is not None and metadata['frames']!=len(packets):
        raise ValueError('packet/frame-count mismatch')
    # MP4 edit lists can retain a final reference packet marked AV_PKT_FLAG_DISCARD.
    # FFmpeg decodes it for references but does not present it. Preserve display PTS;
    # do not count it as an extra frame, extend the video, or ignore the edit list.
    pts=[pts for pts,discarded in packets if not discarded]
    discarded=[pts for pts,discarded in packets if discarded]
    if discarded and (not pts or min(discarded)<=max(pts)):
        raise ValueError('discard packets are supported only after the display timeline tail')
    if len(pts)<2 or abs(pts[0])>1e-6 or not all(math.isfinite(p) for p in pts):
        raise ValueError('source must have finite zero-based video PTS')
    deltas=[b-a for a,b in zip(pts,pts[1:])];step=statistics.median(deltas)
    if step<=0 or any(abs(d-step)>1e-5 for d in deltas) or abs(1/step-metadata['fps'])>.001:
        raise ValueError('nonuniform or duplicate PTS unsupported; stop rather than shift frame timestamps')
    validated_rate=float(1/Fraction(step).limit_denominator(1000000))
    return dict(metadata,reported_fps=metadata['fps'],fps=validated_rate,
        pts=pts,terminal=pts[-1]+step,frames=len(pts),encoded_packet_count=len(packets),
        discarded_tail_packets=len(discarded),source_path=str(Path(source).resolve()))


def sampling_command(source, *, start_seconds=0, count=None):
    command=['ffmpeg','-v','error','-nostdin','-threads','4','-ss',f'{start_seconds:.9f}','-i',str(source),
             '-map','0:v:0','-an','-filter_threads','1','-vf','format=bgr24,scale=160:90:flags=neighbor',
             '-pix_fmt','bgr24','-vsync','0']
    if count is not None:command+=['-frames:v',str(count)]
    return command+['-f','rawvideo','pipe:1']


def load_templates(paths):
    import numpy as np
    images=[]
    for path in paths:
        raw=subprocess.check_output(sampling_command(path,count=1))
        if len(raw)!=160*90*3:raise ValueError('template did not decode to one sampled image')
        images.append(np.frombuffer(raw,np.uint8).reshape(90,160,3).astype(np.float32)/255.)
    return np.stack(images)


def scan_chunk(source, start_frame, count, fps, templates, threshold, *, start_seconds=None):
    import numpy as np
    command=sampling_command(source,start_seconds=start_frame/fps if start_seconds is None else start_seconds,count=count)
    process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    hits=[];minimum=1.;best=None;decoded=0
    try:
        while True:
            raw=process.stdout.read(160*90*3)
            if not raw:break
            if len(raw)!=160*90*3:raise ValueError('partial raw frame from decoder')
            image=np.frombuffer(raw,np.uint8).reshape(90,160,3).astype(np.float32)/255.
            score=float(np.mean((templates-image)**2,axis=(1,2,3)).min())
            frame=start_frame+decoded;decoded+=1
            if score<minimum:minimum,best=score,frame
            if score<=threshold:hits.append(dict(frame=frame,mse=score))
        error=process.stderr.read().decode(errors='replace');code=process.wait()
        if code or decoded!=count:raise ValueError(f'decode mismatch {decoded}/{count}, exit={code}: {error[-1500:]}')
    finally:
        if process.poll() is None:
            process.terminate()
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:process.kill();process.wait()
        process.stdout.close();process.stderr.close()
    return dict(decoded_frames=decoded,hits=hits,minimum_mse=minimum,best_frame=best)


def cached_scan(source, output, chunk, fps, templates, config):
    path=Path(output)/'scan'/f"chunk-{chunk['index']:05d}.json"
    if path.exists():
        result=json.loads(path.read_text())
        if (result.get('identity')!=config['identity'] or result.get('chunk')!=chunk
                or result.get('decoded_frames')!=chunk['end_frame']-chunk['start_frame']
                or any(not chunk['start_frame']<=h['frame']<chunk['end_frame']
                       or not 0<=h['mse']<=config['settings']['threshold'] for h in result['hits'])):
            raise ValueError(f'invalid scan checkpoint: {path}')
        return dict(result,reused=True)
    require_space(output,int(config['settings']['reserve_gb']*1024**3))
    result=scan_chunk(source,chunk['start_frame'],chunk['end_frame']-chunk['start_frame'],fps,
                      templates,config['settings']['threshold'],start_seconds=chunk.get('start_seconds',chunk['start_frame']/fps))
    result.update(identity=config['identity'],chunk=chunk,reused=False);atomic_json(path,result)
    return result


def write_event_evidence(source, events, metadata, output, config):
    """Keep the source frame before the guard, template peak, and frame after it."""
    def worker(event):
        directory=Path(output)/'evidence'/f"event-{event['event_id']:05d}"
        frames=sorted({max(0,event['start_frame']-1),event['peak_frame'],
                       min(metadata['frames']-1,event['end_frame'])})
        if (directory/'evidence.json').exists():
            data=json.loads((directory/'evidence.json').read_text())
            if (data['identity']!=config['identity'] or data['source_frames']!=frames
                    or any(digest(Path(p))!=sha for p,sha in zip(data['images'],data['sha256']))):
                raise ValueError('changed source evidence')
            return data
        if directory.exists():raise ValueError('uncommitted evidence directory; preserve and inspect it')
        temporary=directory.with_name('.'+directory.name+'.'+uuid.uuid4().hex+'.partial');temporary.mkdir()
        first=frames[0];terms='+'.join(f'eq(n\\,{n-first})' for n in frames)
        command=['ffmpeg','-v','error','-nostdin','-threads','2','-ss',f"{metadata['pts'][first]:.9f}",
            '-i',str(source),'-an','-filter_threads','1','-vf',f'select={terms},scale=480:-2',
            '-vsync','0','-frames:v',str(len(frames)),str(temporary/'frame-%02d.jpg')]
        subprocess.run(command,check=True)
        images=sorted(temporary.glob('frame-*.jpg'))
        if len(images)!=len(frames):raise ValueError('missing source evidence frame')
        data=dict(identity=config['identity'],event_id=event['event_id'],source_frames=frames,
            source_seconds=[metadata['pts'][n] for n in frames],
            images=[str(directory/p.name) for p in images],sha256=[digest(p) for p in images])
        atomic_json(temporary/'evidence.json',data);os.rename(temporary,directory)
        return data
    with concurrent.futures.ThreadPoolExecutor(max_workers=config['settings']['workers']) as pool:
        result=list(pool.map(worker,events))
    atomic_json(Path(output)/'evidence'/'index.json',result)
    return result


def detect_normal_interval(source, region, fps, *, adaptive_threshold=2.,min_content_val=10.,
                           min_scene_seconds=2.,downscale=2):
    if region['kind']!='normal':raise ValueError('only normal intervals may enter AdaptiveDetector')
    from scenedetect import open_video, SceneManager, FrameTimecode
    from scenedetect.detectors import AdaptiveDetector
    start,end=region['start_frame'],region['end_frame']
    if end-start<3:return [dict(region)]
    video=open_video(str(source),frame_rate=fps);video.seek(FrameTimecode(start,fps))
    manager=SceneManager();manager.auto_downscale=False;manager.downscale=downscale
    manager.add_detector(AdaptiveDetector(adaptive_threshold=adaptive_threshold,
        min_scene_len=max(1,round(min_scene_seconds*fps)),min_content_val=min_content_val))
    try:
        manager.detect_scenes(video=video,end_time=FrameTimecode(end,fps),show_progress=False)
        detected=manager.get_scene_list(start_in_scene=True)
    finally:
        if hasattr(video,'_cap'):video._cap.release()
    cuts=sorted({start,end,*[b.frame_num for a,b in detected if start<b.frame_num<end]})
    return [dict(region,start_frame=a,end_frame=b) for a,b in zip(cuts,cuts[1:])]


def detect_regions(source, intervals, metadata, output, config):
    settings=config['settings'];parts=[]
    normals=[(i,r) for i,r in enumerate(intervals) if r['kind']=='normal']
    def worker(item):
        index,region=item;path=Path(output)/'normal_detection'/f'region-{index:05d}.json'
        if path.exists():
            data=json.loads(path.read_text())
            if data.get('identity')!=config['identity'] or data.get('region')!=region:
                raise ValueError('changed normal-region checkpoint')
            result=data['parts']
        else:
            result=detect_normal_interval(source,region,metadata['fps'],**{k:settings[k] for k in
                ['adaptive_threshold','min_content_val','min_scene_seconds','downscale']})
            atomic_json(path,dict(identity=config['identity'],region=region,parts=result))
        if (not result or result[0]['start_frame']!=region['start_frame']
                or result[-1]['end_frame']!=region['end_frame']
                or any(p['kind']!='normal' or p['end_frame']<=p['start_frame'] for p in result)
                or any(a['end_frame']!=b['start_frame'] for a,b in zip(result,result[1:]))):
            raise ValueError('normal detector output lost or overlapped source frames')
        return result
    with concurrent.futures.ThreadPoolExecutor(max_workers=settings['workers']) as pool:
        for completed,result in enumerate(pool.map(worker,normals),1):
            parts.extend(result)
            atomic_json(Path(output)/'status.json',dict(phase='normal_detection',completed=completed,total=len(normals),
                pid=os.getpid(),attempt_token=config.get('_attempt_token')))
            print(f'NORMAL {completed}/{len(normals)} -> {len(result)} shots',flush=True)
    parts.extend(dict(r) for r in intervals if r['kind']!='normal')
    parts.sort(key=lambda p:p['start_frame'])
    for index,part in enumerate(parts):
        part['segment_id']=f'segment-{index+1:06d}'
        # Source loader has already validated every PTS; avoid an O(N) validation per segment.
        start,end=part['start_frame'],part['end_frame']
        part['source_start_seconds']=metadata['pts'][start]
        part['source_end_seconds']=metadata['pts'][end] if end<metadata['frames'] else metadata['terminal']
    return parts


def render_segment(source, segment, metadata, output, config):
    output=Path(output);settings=config['settings'];sid=segment['segment_id'];kind=segment['kind']
    if kind not in {'normal','replay','uncertain'} or not sid.startswith('segment-') or '/' in sid:
        raise ValueError('invalid output segment')
    clip=output/'clips'/kind/(sid+'.mp4');thumb=output/'thumbnails'/(sid+'.jpg')
    receipt=output/'receipts'/(sid+'.json');count=segment['end_frame']-segment['start_frame']
    if receipt.exists():
        result=json.loads(receipt.read_text())
        if (result.get('identity')!=config['identity'] or result.get('segment')!=segment
                or not clip.is_file() or digest(clip)!=result.get('clip_sha256')
                or not thumb.is_file() or digest(thumb)!=result.get('thumbnail_sha256')):
            raise ValueError(f'completed media was changed or corrupted: {sid}')
        return dict(result,reused=True)
    if clip.exists():raise ValueError(f'unreceipted final media exists; preserve and inspect before resume: {clip}')
    require_space(output,int(settings['reserve_gb']*1024**3))
    clip.parent.mkdir(exist_ok=True);temp=clip.with_name('.'+sid+'.'+uuid.uuid4().hex+'.partial.mp4')
    start=segment['source_start_seconds'];end=segment['source_end_seconds'];duration=end-start
    if count<=0 or duration<=0:raise ValueError('empty render interval')
    audio_end=metadata['duration'] if segment['end_frame']==metadata['frames'] else end
    audio_duration=max(duration,audio_end-start) if metadata['has_audio'] else duration
    command=['ffmpeg','-v','error','-nostdin','-threads','2','-ss',f'{start:.9f}','-i',str(source),
             '-map','0:v:0','-map','0:a?','-filter_threads','1','-vf',f'trim=end_frame={count},setpts=PTS-STARTPTS']
    if metadata['has_audio']:command+=['-af',f'atrim=end={audio_duration:.9f},asetpts=PTS-STARTPTS']
    if settings['encoder']=='h264_nvenc':command+=['-c:v','h264_nvenc','-preset','p4','-cq','21','-b:v','0']
    else:command+=['-c:v','libx264','-preset','veryfast','-crf','18','-threads','2']
    command+=['-pix_fmt','yuv420p','-vsync','0','-c:a','aac','-b:a','160k',
              '-t',f'{audio_duration:.9f}','-movflags','+faststart',str(temp)]
    run_guarded_encoder(command,output,int(settings['reserve_gb']*1024**3))
    actual=probe_media(temp)
    if (actual['frames']!=count or actual['has_audio']!=metadata['has_audio']
            or actual['width']!=metadata['width'] or actual['height']!=metadata['height']):
        raise ValueError(f'rendered frames/audio/resolution mismatch {sid}: {actual}')
    subprocess.run(['ffmpeg','-v','error','-nostdin','-ss',f'{min(duration/2,max(0,duration-.04)):.9f}',
                    '-i',str(temp),'-vf','scale=480:-2','-frames:v','1',str(thumb)],check=True)
    if not thumb.is_file():raise ValueError(f'thumbnail not generated: {sid}')
    os.replace(temp,clip)
    result=dict(identity=config['identity'],segment=segment,clip_path=str(clip),thumbnail_path=str(thumb),
        clip_sha256=digest(clip),thumbnail_sha256=digest(thumb),frame_count=count,has_audio=actual['has_audio'],
        audio_end_source_seconds=audio_end,command=command,reused=False)
    atomic_json(receipt,result);return result


def write_csv(path, rows):
    rows=list(rows)
    if not rows:return
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def plan_intervals(events, frames, fps, settings):
    if settings['pairing_strategy']=='sequential':
        return sequential_pair_plan(events,frames,fps,settings['min_pair_seconds'],settings['max_pair_seconds'])
    if settings['pairing_strategy']!='isolated':raise ValueError('unknown pairing strategy')
    parts=partition_timeline(events,frames,fps,settings['min_pair_seconds'],settings['max_pair_seconds'])
    return dict(strategy='isolated',event_count=len(events),even_event_count=len(events)%2==0,
                pairs=[],intervals=parts,ready=not any(p['kind']=='uncertain' for p in parts),warnings=[])


def run(source, output, template_paths, options, *, attempt_token=None):
    started=time.monotonic();output=Path(output).resolve()
    if Path(source).resolve(strict=True).is_relative_to(output):
        raise ValueError('output must not contain the source video')
    output.mkdir(parents=True,exist_ok=True)
    with (output/'run.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config=initialize(source,output,template_paths,options);settings=config['settings']
        config=dict(config,_attempt_token=attempt_token or uuid.uuid4().hex)
        atomic_json(output/'status.json',dict(phase='source_metadata',pid=os.getpid(),attempt_token=config['_attempt_token']))
        metadata=read_source(source);atomic_json(output/'source_metadata.json',metadata)
        write_csv(output/'source_timestamps.csv',(
            dict(source_frame=i,pts_seconds=p,end_pts_seconds=metadata['pts'][i+1] if i+1<metadata['frames'] else metadata['terminal'])
            for i,p in enumerate(metadata['pts'])))
        free=require_space(output,int(settings['reserve_gb']*1024**3),config['source_bytes']*12)
        atomic_json(output/'space_preflight.json',dict(free_bytes=free,reserve_gb=settings['reserve_gb'],
            projected_output_upper_estimate_bytes=config['source_bytes']*12,source_bytes=config['source_bytes']))
        templates=load_templates(template_paths);n=metadata['frames'];chunk_frames=max(1,round(settings['chunk_seconds']*metadata['fps']))
        chunks=[dict(index=i,start_frame=start,end_frame=min(n,start+chunk_frames),start_seconds=metadata['pts'][start])
                for i,start in enumerate(range(0,n,chunk_frames))]
        hits=[];scanned=0
        with concurrent.futures.ThreadPoolExecutor(max_workers=settings['workers']) as pool:
            for completed,result in enumerate(pool.map(lambda c:cached_scan(source,output,c,metadata['fps'],templates,config),chunks),1):
                hits.extend(result['hits']);scanned+=result['decoded_frames']
                atomic_json(output/'status.json',dict(phase='replay_scan',completed=completed,total=len(chunks),
                    scanned_frames=scanned,total_frames=n,hits=len(hits),pid=os.getpid(),attempt_token=config['_attempt_token']))
                print(f'SCAN {completed}/{len(chunks)} frames={scanned}/{n} hits={len(hits)}',flush=True)
        events=make_events(hits,n,metadata['fps'],settings['pre_seconds'],settings['post_seconds'])
        pairing=plan_intervals(events,n,metadata['fps'],settings);intervals=pairing['intervals']
        atomic_json(output/'pairing.json',pairing)
        for event in events:
            event['peak_source_seconds']=metadata['pts'][event['peak_frame']]
            event['start_source_seconds']=metadata['pts'][event['start_frame']]
            event['end_source_seconds']=metadata['pts'][event['end_frame']] if event['end_frame']<n else metadata['terminal']
        atomic_json(output/'events.json',events);atomic_json(output/'intervals.json',intervals)
        write_csv(output/'events.csv',[{k:v for k,v in e.items() if k!='matching_frames'} for e in events])
        atomic_json(output/'status.json',dict(phase='source_evidence',events=len(events),pid=os.getpid(),attempt_token=config['_attempt_token']))
        write_event_evidence(source,events,metadata,output,config)
        atomic_json(output/'status.json',dict(phase='normal_detection',events=len(events),regions=len(intervals),pid=os.getpid(),attempt_token=config['_attempt_token']))
        parts=detect_regions(source,intervals,metadata,output,config)
        if (parts[0]['start_frame']!=0 or parts[-1]['end_frame']!=n
                or any(a['end_frame']!=b['start_frame'] for a,b in zip(parts,parts[1:]))):
            raise ValueError('final plan does not cover every source frame exactly once')
        atomic_json(output/'manifest.planned.json',parts)
        results=[]
        with concurrent.futures.ThreadPoolExecutor(max_workers=settings['workers']) as pool:
            for completed,result in enumerate(pool.map(lambda s:render_segment(source,s,metadata,output,config),parts),1):
                results.append(result)
                atomic_json(output/'status.json',dict(phase='rendering',completed=completed,total=len(parts),
                    last_segment=result['segment']['segment_id'],pid=os.getpid(),attempt_token=config['_attempt_token']))
                print(f'RENDER {completed}/{len(parts)} {result["segment"]["kind"]}',flush=True)
        rows=[]
        for result in results:
            s=result['segment'];kind=s['kind']
            rows.append(dict(segment_id=s['segment_id'],kind=kind,label='回放' if kind=='replay' else '',
                label_origin='template_mse' if kind=='replay' else '',label_locked=kind=='replay',
                review_status='needs_confirmation' if kind=='uncertain' else 'algorithm_labeled' if kind=='replay' else 'unlabeled',
                source_start_frame=s['start_frame'],source_end_frame_exclusive=s['end_frame'],
                source_start_seconds=s['source_start_seconds'],source_end_seconds=s['source_end_seconds'],
                source_start_timecode=timecode(s['source_start_seconds']),source_end_timecode=timecode(s['source_end_seconds']),
                frame_count=result['frame_count'],clip_path=result['clip_path'],thumbnail_path=result['thumbnail_path'],
                clip_sha256=result['clip_sha256']))
        atomic_json(output/'manifest.json',rows);write_csv(output/'manifest.csv',rows)
        if digest(source)!=config['source_sha256']:raise ValueError('source changed during run')
        counts={kind:sum(s['kind']==kind for s in parts) for kind in ['normal','replay','uncertain']}
        summary=dict(status='complete',source=str(source),output=str(output),frames=n,
            preserved_output_frames=sum(r['frame_count'] for r in results),events=len(events),segments=len(parts),
            counts=counts,elapsed_seconds=round(time.monotonic()-started,2),identity=config['identity'],
            annotation_imported=False,original_source_sha256=config['source_sha256'],
            pairing_strategy=pairing['strategy'],pairing_ready=pairing['ready'],pairing_warnings=pairing['warnings'],
            replay_boundary_margin='0.5 seconds pre-peak /1.0 seconds post-peak; may include live context',
            uncertain_regions_require_confirmation=bool(counts['uncertain']))
        atomic_json(output/'summary.json',summary);atomic_json(output/'status.json',dict(phase='complete',**summary))
        print('REPLAY_FIRST_COMPLETE '+json.dumps(summary,ensure_ascii=False),flush=True)
        return summary


def timecode(seconds):
    milliseconds=round(seconds*1000);hours,milliseconds=divmod(milliseconds,3600000)
    minutes,milliseconds=divmod(milliseconds,60000);secs,ms=divmod(milliseconds,1000)
    return f'{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--template',type=Path,action='append',required=True)
    p.add_argument('--workers',type=int,default=2);p.add_argument('--chunk-seconds',type=float,default=600)
    p.add_argument('--encoder',choices=['h264_nvenc','libx264'],default='h264_nvenc')
    p.add_argument('--reserve-gb',type=float,default=20)
    p.add_argument('--pairing-strategy',choices=['sequential','isolated'],default='sequential')
    p.add_argument('--min-replay-seconds',type=float,default=2.)
    p.add_argument('--max-replay-seconds',type=float,default=45.)
    args=p.parse_args();token=uuid.uuid4().hex
    try:run(args.source,args.output,args.template,dict(workers=args.workers,chunk_seconds=args.chunk_seconds,
                                                    encoder=args.encoder,reserve_gb=args.reserve_gb,
                                                    pairing_strategy=args.pairing_strategy,
                                                    min_pair_seconds=args.min_replay_seconds,
                                                    max_pair_seconds=args.max_replay_seconds),attempt_token=token)
    except BaseException as error:
        if args.output.is_dir():
            prior=json.loads((args.output/'status.json').read_text()) if (args.output/'status.json').is_file() else {}
            if prior.get('attempt_token')==token:
                atomic_json(args.output/'failure.json',dict(error=repr(error),last_status=prior,pid=os.getpid()))
                atomic_json(args.output/'status.json',dict(phase='failed',error=repr(error),last_status=prior,pid=os.getpid(),attempt_token=token))
        raise


if __name__=='__main__':main()
