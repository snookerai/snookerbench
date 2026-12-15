"""Batch source-time frame segmentation. All inference is local and auditable."""
import bisect
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import fcntl
import hashlib
import json
from pathlib import Path
import re
import shutil
import time
import traceback

import cv2
from media import digest,export_interval,extract_images,keyframe_index,probe,write_json
from ocr import DigitOCR,PROFILES,profile_affinity
from timeline import plan_frames,stable_states,score_history
from vision import rack_evidence


def now():return datetime.now(timezone.utc).isoformat()


def input_sources(inputs,output):
    output=Path(output).resolve();found=[]
    for item in inputs:
        p=Path(item).expanduser().resolve()
        if p.is_dir():
            found.extend(x.resolve() for x in sorted(p.rglob('*')) if x.is_file() and x.suffix.lower() in ('.mp4','.mkv','.mov','.ts','.webm') and not x.is_relative_to(output))
        elif p.suffix.lower()=='.json':
            values=json.loads(p.read_text())
            if not isinstance(values,list):raise ValueError('input JSON must be a list of video paths')
            found.extend((p.parent/Path(x)).expanduser().resolve() for x in values)
        else:found.append(p)
    result=list(dict.fromkeys(found))
    if not result:raise ValueError('no source videos')
    return result


def claim_run(path,identity,resume):
    path=Path(path)
    if path.exists():
        old=json.loads(path.read_text())
        if not resume:raise ValueError('run exists; use --resume or a new output directory')
        if old['identity']!=identity:raise ValueError('source/config/code identity changed; use a new output directory')
        return old
    state=dict(status='running',phase='created',created_at=now(),identity=identity)
    write_json(path,state);return state


def snap_partition(frames,keys,duration,fallback='error'):
    if not keys:raise ValueError('no keyframes')
    starts=[]
    for f in frames:
        j=bisect.bisect_left(keys,f['start_seconds']-.000001)
        if j>=len(keys):raise ValueError('no next keyframe before EOF')
        start=max(0.,keys[j])
        # Prefer retaining the requested pre-break lead-in. A forward keyframe
        # can already follow the break when the scoreboard appears late.
        prior=f.get('previous_play_last_seconds')
        if start>f['start_seconds']+.000001 and j and prior is not None and keys[j-1]>prior+.04:
            start=max(0.,keys[j-1])
        if start>f.get('anchor_seconds',f['start_seconds']+10)+.000001 and not (not starts and f['start_seconds']==0 and start<=.1):
            prior=f.get('previous_play_last_seconds');earlier=keys[max(0,j-1)]
            if prior is not None and earlier>prior+.04 and earlier<=f.get('anchor_seconds',f['start_seconds']):start=max(0.,earlier)
            elif fallback in ('h264_nvenc','libx264'):
                start=f['start_seconds'];f['export_encoder']=fallback;f['encoding_reason']='no_safe_keyframe_before_opening'
            else:raise ValueError('no safe copy keyframe before opening; use --encoder h264_nvenc or libx264')
        if not starts and start<=.1 and f['start_seconds']==0:start=max(0.,keys[0])
        starts.append(start)
    if any(b<=a for a,b in zip(starts,starts[1:])):raise ValueError('two game boundaries snap to same keyframe')
    for i,f in enumerate(frames):
        f['actual_start_seconds']=starts[i]
        f['actual_end_seconds']=starts[i+1] if i+1<len(starts) else min(duration,f['end_seconds'])
        f['copy_preroll_seconds']=max(0.,f['start_seconds']-starts[i])
        f['copy_boundary_shift_seconds']=starts[i]-f['start_seconds']


def code_identity():
    h=hashlib.sha256()
    for p in sorted(Path(__file__).parent.glob('*')):
        if p.suffix in ('.py','.json'):h.update(p.name.encode());h.update(p.read_bytes())
    return h.hexdigest()


def effective_config(options):
    config={k:v for k,v in options.items() if k not in ('resume','gpu_index')}
    profile=config.get('profile','auto')
    if profile not in ('auto',*[p['name'] for p in PROFILES]):
        path=Path(profile).expanduser().resolve(strict=True)
        config.update(profile=str(path),profile_content_sha256=digest(path))
    return config


def calibration(rows,engine,profile_name,workers):
    if profile_name not in ('auto',*[p['name'] for p in PROFILES]):
        profiles=json.loads(Path(profile_name).read_text());profiles=profiles if isinstance(profiles,list) else [profiles]
    else:profiles=[p for p in PROFILES if profile_name=='auto' or p['name']==profile_name]
    indices=set(range(min(30,len(rows))))
    indices.update(round(i*(len(rows)-1)/39) for i in range(40))
    samples=[rows[i] for i in sorted(indices)]
    results=[]
    for profile in profiles:
        with ThreadPoolExecutor(workers) as pool:
            reads=list(pool.map(lambda r:engine.read(r['image'],r['seconds'],profile,points=False),samples))
        valid=[r for r in reads if r['left'] is not None and r['best_of'] is not None]
        votes=Counter(r['best_of'] for r in valid)
        affinities=[profile_affinity(r['image'],profile) for r in valid]
        affinities=[v for v in affinities if v is not None]
        affinity=sorted(affinities)[len(affinities)//2] if affinities else 0.
        results.append(dict(profile=profile,valid=len(valid),layout_affinity=affinity,best_of=votes.most_common(1)[0][0] if votes else None,reads=reads))
    usable=[r for r in results if r['valid']>=3]
    if not usable:raise ValueError('scoreboard auto calibration failed; supply a feed profile and inspect calibration images')
    use_layout=max(r['layout_affinity'] for r in usable)>=.25
    selected=max(usable,key=lambda x:(round(x['layout_affinity'],2) if use_layout else 0,x['valid']))
    engine.best_of=selected['best_of']
    return selected['profile'],dict(selected_profile=selected['profile']['name'],best_of=engine.best_of,candidates=results)


def scan_rows(images,engine,profile,path,workers,update):
    known={}
    if path.exists():known={r['image']:r for r in json.loads(path.read_text())}
    results=[]
    def read(row):
        if row['image'] in known:return known[row['image']]
        value=engine.read(row['image'],row['seconds'],profile)
        value.update(rack_evidence(row['image']));return value
    with ThreadPoolExecutor(workers) as pool:
        for i,result in enumerate(pool.map(read,images),1):
            results.append(result)
            if i%100==0:
                write_json(path,results);update(scanned=i,total=len(images),ocr_calls=engine.calls,ocr_recoveries=len(engine.recoveries))
    write_json(path,results);update(scanned=len(images),total=len(images),ocr_calls=engine.calls,ocr_recoveries=len(engine.recoveries))
    return results


def refine_window(state,frame,duration):
    t=state['first_seconds'];anchor=frame['anchor_seconds']
    if frame['boundary_reason'] in ('rack_and_zero_points','rack_before_score_display'):
        return max(0,min(t-5,anchor-12)),min(duration,max(t+5,anchor+12))
    return max(0,t-60),min(duration,t+100)


def ensure_score_continuity(source,output,reads,engine,profile,options,info,update,stage):
    """Use observed history as a hard constraint; re-read gaps, never fill wins."""
    original_pairs={(s['left'],s['right']) for s in stable_states(reads)}
    for attempt in range(3):
        states=stable_states(reads);report=score_history(states,reads)
        write_json(output/f'score_history_{stage}.json',report)
        if report['valid']:
            if attempt:
                restored=plan_frames(reads,states,info['duration'])['frames']
                uncertain=[]
                for i,f in enumerate(restored):
                    if not i or tuple(f['frame_score']) in original_pairs:continue
                    prior=f['previous_play_last_seconds']
                    earlier_zero=[r for r in reads if prior is not None and prior<r['seconds']<f['anchor_seconds']
                        and r.get('points_left')==0 and r.get('points_right')==0]
                    if f['boundary_reason'] in ('score_change','zero_points') or prior is None or len(earlier_zero)>=2:
                        uncertain.append(dict(score=f['frame_score'],first_score_seconds=states[i]['first_seconds'],
                            possible_earlier_reset_seconds=min((r['seconds'] for r in earlier_zero),default=None)))
                if uncertain:
                    write_json(output/'continuity_review.json',dict(stage=stage,history=report,
                        reason='recovered_score_needs_opening_review',openings=uncertain))
                    raise ValueError('score continuity recovered but opening boundary needs review; inspect continuity_review.json')
            return reads,states
        if not states:raise ValueError('no reliable score states for continuity check')
        if attempt==2:break
        update(phase='continuity_recheck',continuity_stage=stage,continuity_round=attempt+1,continuity_issues=report['issues'])
        extra=[]
        for i,issue in enumerate(report['issues']):
            start=max(0.,issue['search_start_seconds']-8);end=min(info['duration'],issue['end_seconds']+8)
            directory=output/'continuity'/f'{stage}-r{attempt+1}-gap{i:03d}'
            images=extract_images(source,directory,mode='regular',start=start,end=end,interval=1,
                width=min(info['width'],max(1920,options.get('width',1280))))
            extra.extend(scan_rows(images,engine,profile,directory/'reads.json',options.get('workers',8),update))
        merged={round(r['seconds'],2):r for r in reads}
        merged.update({round(r['seconds'],2):r for r in extra})
        reads=sorted(merged.values(),key=lambda r:r['seconds'])
        write_json(output/'continuity'/f'{stage}-resolved-reads.json',reads)
    write_json(output/'continuity_review.json',dict(stage=stage,**report))
    raise ValueError('score continuity unresolved; inspect continuity_review.json before exporting')


def process_video(source,output,options):
    source=Path(source).resolve(strict=True);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    with (output/'run.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('another worker is processing this source')
        cv2.setNumThreads(1)
        stat=source.stat();config=effective_config(options)
        identity=dict(source=str(source),size=stat.st_size,mtime_ns=stat.st_mtime_ns,config=config,code_sha256=code_identity())
        run=claim_run(output/'run.json',identity,options.get('resume',False));began=time.monotonic();phase_clock=[began,None]
        timings=[]
        def update(**fields):
            phase=fields.get('phase')
            if phase and phase!=phase_clock[1]:
                tick=time.monotonic()
                if phase_clock[1]:timings.append(dict(phase=phase_clock[1],seconds=round(tick-phase_clock[0],3)))
                phase_clock[:]=[tick,phase];run['stage_timings_this_attempt']=timings
            run.update(fields,updated_at=now());write_json(output/'run.json',run)
            print(json.dumps(dict(source=source.name,**fields),ensure_ascii=False),flush=True)
        try:
            update(status='running',phase='source_probe')
            info=probe(source)
            if abs(info['video_start'])>.1:raise ValueError('nonzero source video start needs an explicit timestamp profile')
            reserve=options.get('reserve_gib',20)*1024**3
            if shutil.disk_usage(output).free<reserve+stat.st_size:raise OSError('insufficient space for source-sized exports plus reserve')
            source_sha=run.get('source_sha256') or digest(source);update(source_sha256=source_sha,media=info)
            update(phase='keyframe_extraction')
            images=extract_images(source,output/'coarse',width=options.get('width',1280))
            engine=DigitOCR(options.get('tesseract','tesseract'),diagnostics_dir=output/'ocr_recovery')
            update(phase='profile_calibration',keyframes=len(images))
            profile,cal=calibration(images,engine,options.get('profile','auto'),options.get('workers',8))
            write_json(output/'calibration.json',cal);update(profile=profile['name'],best_of=engine.best_of)
            update(phase='coarse_ocr')
            reads=scan_rows(images,engine,profile,output/'coarse_reads.json',options.get('workers',8),update)
            reads,states=ensure_score_continuity(source,output,reads,engine,profile,options,info,update,'coarse')
            coarse_plan=plan_frames(reads,states,info['duration'],options.get('preroll',5))
            coarse_frames={tuple(f['frame_score']):f for f in coarse_plan['frames']}
            update(phase='opening_refinement',score_states=states)
            dense=[]
            for i,state in enumerate(states):
                if state['terminal']:continue
                start,end=refine_window(state,coarse_frames[(state['left'],state['right'])],info['duration'])
                directory=output/'refine'/f'state-{i:03d}'
                # A verified imported/existing scan may cover a wider window.
                # Keep its full range; extract_images still verifies source,
                # mode, resolution, sampling interval, and every image hash.
                if (directory/'images.json').exists():
                    cached=json.loads((directory/'images.json').read_text())['settings']
                    if cached['start']<=start and cached['end']>=end:start,end=cached['start'],cached['end']
                rows=extract_images(source,directory,mode='regular',start=start,end=end,width=options.get('width',1280))
                dense.extend(scan_rows(rows,engine,profile,output/'refine'/f'reads-{i:03d}.json',options.get('workers',8),lambda **f:update(refine_state=i,**f)))
            # Near-identical sample times count once, so coarse+dense do not manufacture consensus.
            merged={round(r['seconds'],2):r for r in reads}
            merged.update({round(r['seconds'],2):r for r in dense});reads=sorted(merged.values(),key=lambda r:r['seconds'])
            write_json(output/'all_reads.json',reads)
            reads,states=ensure_score_continuity(source,output,reads,engine,profile,options,info,update,'final')
            write_json(output/'all_reads.json',reads)
            write_json(output/'score_history.json',score_history(states,reads))
            plan=plan_frames(reads,states,info['duration'],options.get('preroll',5))
            frames=plan['frames'];encoder=options.get('encoder','copy')
            if encoder=='copy':
                index=keyframe_index(source);snap_partition(frames,[r['pts'] for r in index],info['duration'],options.get('copy_fallback','h264_nvenc'))
                for frame in frames:
                    if frame.get('export_encoder',encoder)!='copy':continue
                    start=frame['actual_start_seconds']
                    if start>0:
                        key=next(r for r in index if abs(r['pts']-start)<.00001)
                        if key==index[0]:frame['copy_seek_seconds']=0.
                        elif key['dts'] is None:raise ValueError('selected copy keyframe has no DTS')
                        else:frame['copy_seek_seconds']=max(0.,key['dts']-.001)
            else:
                for f in frames:f.update(actual_start_seconds=f['start_seconds'],actual_end_seconds=f['end_seconds'])
            write_json(output/'plan.json',plan);update(phase='export',frame_count=len(frames),review_count=sum(f['needs_review'] for f in frames),exported=0)
            receipts=[]
            for i,frame in enumerate(frames,1):
                if shutil.disk_usage(output).free<reserve:raise OSError('free space fell below reserve')
                receipts.append(export_interval(source,frame,output/'clips',frame.get('export_encoder',encoder),source_sha=source_sha,
                    hardware_decode=not options.get('cpu_decode',False),gpu_index=options.get('gpu_index')))
                write_json(output/'exports.json',receipts);update(exported=i,frame_count=len(frames))
            update(phase='verification')
            if (source.stat().st_size,source.stat().st_mtime_ns)!=(stat.st_size,stat.st_mtime_ns) or digest(source)!=source_sha:
                raise ValueError('source changed during processing')
            if effective_config(options)!=config:raise ValueError('external profile changed during processing')
            import csv
            with (output/'manifest.csv').open('w',newline='') as f:
                keys=['frame_number','frame_score','start_seconds','end_seconds','actual_start_seconds','actual_end_seconds','boundary_reason','needs_review','review_reasons','source_end_unconfirmed','clip_path']
                writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader()
                for frame,receipt in zip(frames,receipts):writer.writerow({k:receipt['clip_path'] if k=='clip_path' else frame.get(k) for k in keys})
            update(status='complete',phase='complete',elapsed_this_attempt_seconds=round(time.monotonic()-began,2),completed_at=now(),frames=len(frames),clips_verified=len(receipts))
            return dict(status='complete',source=str(source),output=str(output),frames=len(frames),needs_review=sum(f['needs_review'] for f in frames))
        except Exception as e:
            update(status='failed',error=str(e),traceback=traceback.format_exc());raise


def run_batch(sources,output,options):
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True);videos=[]
    for source in sources:
        source=Path(source).resolve();safe=re.sub(r'[^\w.-]+','_',source.stem)[:90]+'-'+hashlib.sha256(str(source).encode()).hexdigest()[:10]
        try:result=process_video(source,output/safe,options)
        except Exception as e:result=dict(source=str(source),output=str(output/safe),status='failed',error=str(e))
        videos.append(result);summary=dict(status='complete' if all(v['status']=='complete' for v in videos) else 'partial_failure',updated_at=now(),videos=videos)
        write_json(output/'batch.json',summary)
    return summary
