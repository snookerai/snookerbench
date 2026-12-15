"""Timestamped extraction and receipted per-frame media export."""
import bisect
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import uuid
import time
from fractions import Fraction


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with temp.open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    temp.replace(path)


def probe(path):
    data=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries',
        'stream=codec_type,codec_name,width,height,nb_frames,start_time,duration,avg_frame_rate:format=duration,start_time',
        '-of','json',str(path)],text=True))
    videos=[s for s in data['streams'] if s['codec_type']=='video']
    if len(videos)!=1:raise ValueError('one video stream required')
    v=videos[0];audio=[s for s in data['streams'] if s['codec_type']=='audio']
    n=v.get('nb_frames');return dict(width=v['width'],height=v['height'],codec=v['codec_name'],has_audio=bool(audio),
        audio_codecs=[s['codec_name'] for s in audio],duration=float(data['format']['duration']),
        video_start=float(v.get('start_time',0)),video_duration=float(v.get('duration',data['format']['duration'])),
        fps=v['avg_frame_rate'],frames=int(n) if n and n!='N/A' else None)


def showinfo_timestamps(log):
    scale=None;times=[]
    for line in log.splitlines():
        if 'showinfo' not in line:continue
        config=re.search(r'config in time_base:\s*(\d+/\d+)',line)
        if config:scale=Fraction(config[1])
        match=re.search(r'\bn:\s*\d+\s+pts:\s*(-?\d+)\s+pts_time:',line)
        if match:
            if scale is None:raise ValueError('missing showinfo timebase')
            times.append(float(int(match[1])*scale))
    return times


def extract_images(source,output,mode='keyframes',start=None,end=None,interval=1,width=640):
    source=Path(source).resolve(strict=True);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    settings=dict(source=str(source),bytes=source.stat().st_size,mtime=source.stat().st_mtime_ns,
        mode=mode,start=start,end=end,interval=interval,width=width)
    index=output/'images.json'
    if index.exists():
        old=json.loads(index.read_text())
        if old['settings']!=settings:raise ValueError('image extraction configuration changed')
        for row in old['rows']:
            if digest(row['image'])!=row['sha256']:raise ValueError('extracted image changed')
        return old['rows']
    attempt=output/('attempt-'+uuid.uuid4().hex);attempt.mkdir()
    cmd=['ffmpeg','-hide_banner','-nostdin','-threads','2','-copyts']
    if mode=='keyframes':cmd+=['-skip_frame','nokey']
    if start is not None:cmd+=['-seek_timestamp','1','-ss',f'{start:.9f}']
    if end is not None:cmd+=['-t',f'{end-(start or 0)+2:.9f}']
    cmd+=['-i',str(source)]
    filters=[f'scale={width}:-2']
    if end is not None:filters.append(f'trim=start={start or 0}:end={end}')
    if mode!='keyframes':filters.append(f'fps=1/{interval}')
    filters.append('showinfo')
    cmd+=['-map','0:v:0','-an','-sn','-filter_threads','1','-vf',','.join(filters),'-q:v','3','-vsync','0',str(attempt/'frame-%06d.jpg')]
    log=output/('extract-'+attempt.name+'.log')
    with log.open('wb') as f:p=subprocess.run(cmd,stdout=subprocess.DEVNULL,stderr=f)
    if p.returncode:raise RuntimeError('frame extraction failed: '+log.read_text(errors='replace')[-1400:])
    times=showinfo_timestamps(log.read_text(errors='replace'))
    images=sorted(attempt.glob('frame-*.jpg'))
    if not images or len(images)!=len(times):raise ValueError('frame/timestamp count mismatch')
    if any(b<=a for a,b in zip(times,times[1:])):raise ValueError('non-increasing extracted timestamps')
    rows=[dict(seconds=ts,image=str(image),sha256=digest(image)) for ts,image in zip(times,images)]
    write_json(index,dict(settings=settings,rows=rows));return rows


def keyframe_index(source):
    raw=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_packets',
        '-show_entries','packet=pts_time,dts_time,flags','-of','csv=p=0',str(source)],text=True)
    return sorted([dict(pts=float(parts[0]),dts=float(parts[1]) if parts[1]!='N/A' else None)
                  for line in raw.splitlines() if line.strip() for parts in [line.split(',')]
                  if len(parts)>2 and 'K' in parts[2]],key=lambda r:r['pts'])


def keyframe_times(source):return [r['pts'] for r in keyframe_index(source)]


def first_frame_hash(path,seek):
    raw=subprocess.check_output(['ffmpeg','-v','error','-nostdin','-threads','2','-seek_timestamp','1','-ss',f'{seek:.9f}','-i',str(path),
        '-map','0:v:0','-an','-sn','-frames:v','1','-vf','format=yuv420p','-f','framemd5','-'],text=True)
    hashes=[line.rsplit(',',1)[-1].strip() for line in raw.splitlines() if line and not line.startswith('#')]
    if len(hashes)!=1:raise ValueError('could not verify first decoded frame')
    return hashes[0]


def video_packet_end(path):
    raw=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_packets','-show_entries',
        'packet=pts_time,duration_time,flags','-of','csv=p=0',str(path)],text=True)
    ends=[float(p[0])+(float(p[1]) if p[1]!='N/A' else 0.) for line in raw.splitlines()
          for p in [line.split(',')] if len(p)>=3 and p[0]!='N/A' and 'D' not in p[2]]
    if not ends:raise ValueError('no displayed video packet timestamps')
    return max(ends)


def export_interval(source,frame,output,encoder='copy',keys=None,source_sha=None,hardware_decode=False,gpu_index=None):
    if gpu_index is not None and (type(gpu_index) is not int or gpu_index<0):raise ValueError('invalid CUDA GPU index')
    source=Path(source).resolve(strict=True);output=Path(output);output.mkdir(exist_ok=True,parents=True)
    source_sha=source_sha or digest(source);info=probe(source)
    start=float(frame.get('actual_start_seconds',frame['start_seconds']));end=float(frame.get('actual_end_seconds',frame['end_seconds']))
    requested_start=float(frame['start_seconds']);requested_end=float(frame['end_seconds'])
    if encoder=='copy' and 'actual_start_seconds' not in frame:
        keys=keyframe_times(source) if keys is None else keys
        if not keys:raise ValueError('copy mode needs keyframes')
        start=keys[max(0,bisect.bisect_right(keys,start)-1)]
    seek=start
    if encoder=='copy' and start>0:
        if 'copy_seek_seconds' in frame:seek=frame['copy_seek_seconds']
        else:
            entry=next((r for r in keyframe_index(source) if abs(r['pts']-start)<.00001),None)
            if entry is None:raise ValueError('copy start needs a known keyframe DTS')
            if entry==keyframe_index(source)[0]:seek=0.
            elif entry['dts'] is None:raise ValueError('copy start needs a known keyframe DTS')
            else:seek=max(0.,entry['dts']-.001)
    if not 0<=start<end<=info['duration']+.1:raise ValueError('invalid export range')
    sid=f"frame-{frame['frame_number']:04d}"
    cuda=bool(hardware_decode and encoder=='h264_nvenc' and info['codec']=='h264')
    identity=dict(source_sha256=source_sha,start=start,end=end,encoder=encoder,seek=seek,hardware_decode=cuda)
    receipt=output/(sid+'.json')
    if receipt.exists():
        old=json.loads(receipt.read_text())
        if old['identity']!=identity or digest(old['clip_path'])!=old['clip_sha256'] or digest(old['thumbnail_path'])!=old['thumbnail_sha256']:
            raise ValueError('completed export changed; do not overwrite')
        return dict(old,reused=True)
    if encoder=='copy' and (info['codec']!='h264' or any(c!='aac' for c in info['audio_codecs'])):
        suffix='.mkv'
    else:suffix='.mp4'
    clip=output/(sid+suffix);thumb=output/(sid+'.jpg')
    if clip.exists() or thumb.exists():raise ValueError('unreceipted output exists; inspect before resume')
    if shutil.disk_usage(output).free<2*1024**3:raise OSError('less than2GiB free before export')
    temp=output/(sid+'.'+uuid.uuid4().hex+'.partial'+suffix)
    cmd=['ffmpeg','-v','error','-nostdin','-threads','1' if cuda else '2']
    if cuda:
        cmd+=['-hwaccel','cuda','-hwaccel_output_format','cuda','-c:v','h264_cuvid','-surfaces','32']
        if gpu_index is not None:cmd+=['-hwaccel_device',str(gpu_index),'-gpu',str(gpu_index)]
    cmd+=['-seek_timestamp','1','-ss',f'{seek:.9f}','-i',str(source)]
    # Copying after input seek alone retains the preceding GOP in some MKVs.
    # Seek just before the selected keyframe DTS, then discard earlier packets.
    if encoder=='copy' and seek>0:cmd+=['-ss','0']
    cmd+=['-t',f'{end-seek:.9f}','-map','0:v:0','-map','0:a?','-sn']
    if encoder=='copy':cmd+=['-c','copy','-avoid_negative_ts','make_zero']
    elif encoder=='h264_nvenc':cmd+=['-c:v','h264_nvenc','-preset','p4','-cq','21','-b:v','0','-c:a','aac','-b:a','160k','-vsync','0']
    elif encoder=='libx264':cmd+=['-c:v','libx264','-preset','veryfast','-crf','20','-threads','2','-c:a','aac','-b:a','160k','-vsync','0']
    else:raise ValueError('unsupported encoder')
    if encoder=='h264_nvenc' and gpu_index is not None:cmd+=['-gpu',str(gpu_index)]
    if suffix=='.mp4':cmd+=['-movflags','+faststart']
    encode_started=time.monotonic()
    with (output/(sid+'.encode.log')).open('wb') as log:p=subprocess.run(cmd+[str(temp)],stdout=subprocess.DEVNULL,stderr=log)
    encode_seconds=time.monotonic()-encode_started
    if p.returncode or (cuda and (output/(sid+'.encode.log')).read_text(errors='replace').strip()):
        raise RuntimeError('export/decode failed (for CUDA errors try --cpu-decode in a new output): '+str(output/(sid+'.encode.log')))
    actual=probe(temp)
    if not actual['has_audio']==info['has_audio'] or abs(actual['duration']-(end-start))>2:
        raise ValueError('export duration/audio mismatch')
    first_hash=first_frame_hash(temp,0)
    reference=first_frame_hash(source,start) if encoder=='copy' else None
    if encoder=='copy' and first_hash!=reference:raise ValueError('copy first frame differs from selected source keyframe')
    packet_end=video_packet_end(temp)
    tmpthumb=output/(sid+'.'+uuid.uuid4().hex+'.jpg')
    p=subprocess.run(['ffmpeg','-v','error','-nostdin','-threads','2','-ss',str(min(10,(end-start)/2)),
        '-i',str(temp),'-frames:v','1','-vf','scale=640:-2',str(tmpthumb)],capture_output=True)
    if p.returncode:raise RuntimeError('thumbnail generation failed')
    temp.replace(clip);tmpthumb.replace(thumb)
    result=dict(identity=identity,frame_number=frame['frame_number'],clip_path=str(clip),thumbnail_path=str(thumb),
        clip_sha256=digest(clip),thumbnail_sha256=digest(thumb),requested_start_seconds=requested_start,
        requested_end_seconds=requested_end,actual_start_seconds=start,actual_end_seconds=end,
        output_video_first_pts=actual['video_start'],source_time_mapping='actual_start + (output_pts - output_video_first_pts)',
        encoded_source_end_seconds=start+packet_end-actual['video_start'],
        packet_tail_overshoot_seconds=max(0.,start+packet_end-actual['video_start']-end),
        first_decoded_frame_md5=first_hash,source_reference_frame_md5=reference,
        encoding_elapsed_seconds=round(encode_seconds,3),decode_backend='h264_cuvid' if cuda else 'software_or_copy',gpu_index=gpu_index,
        media=actual,reused=False)
    write_json(receipt,result);return result
