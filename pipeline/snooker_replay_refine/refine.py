"""Replay-guided refinement, separate from the original scene detector and labels."""
import argparse
import hashlib
import json
import math
import re
import subprocess
from fractions import Fraction
from pathlib import Path
from statistics import median


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            sha.update(chunk)
    return sha.hexdigest()


def group_hits(frames, max_gap=5):
    if max_gap < 1 or any(type(f) is not int or f < 0 for f in frames):
        raise ValueError('invalid hit frames or maximum gap')
    groups = []
    for frame in sorted(set(frames)):
        if not groups or frame - groups[-1][-1] > max_gap:
            groups.append([])
        groups[-1].append(frame)
    return groups


def expand_event(hits, red_fractions, fps, padding=2):
    """Bound the red animated bumper using local background plus conservative padding."""
    if not hits or fps <= 0 or not math.isfinite(fps) or padding < 0:
        raise ValueError('invalid event expansion inputs')
    peak = hits[len(hits) // 2]
    if peak >= len(red_fractions) or any(not math.isfinite(v) or not 0 <= v <= 1 for v in red_fractions):
        raise ValueError('invalid graphic evidence')
    radius = max(5, math.ceil(fps))
    low, high = max(0, peak - radius), min(len(red_fractions), peak + radius + 1)
    background_count = min(5, max(1, (high-low)//4))
    baseline = max(median(red_fractions[low:low+background_count]),
                   median(red_fractions[high-background_count:high]))
    threshold = baseline + 0.01
    left, right = peak, peak + 1
    while left > low and red_fractions[left-1] > threshold:
        left -= 1
    while right < high and red_fractions[right] > threshold:
        right += 1
    reliable = (red_fractions[peak] > baseline + 0.05 and left > low and right < high)
    return dict(peak_frame=peak, start_frame=max(0, left-padding),
                end_frame=min(len(red_fractions), right+padding), reliable=bool(reliable),
                matching_frames=hits, core_start_frame=left, core_end_frame=right,
                background_red_fraction=baseline, red_threshold=threshold)


def plan_segments(total_frames, fps, events, single_role=None, edge_seconds=1.0):
    if type(total_frames) is not int or total_frames <= 0 or not math.isfinite(fps) or fps <= 0:
        raise ValueError('positive frame count and finite frame rate required')
    if not math.isfinite(edge_seconds) or edge_seconds < 0 or single_role not in {None, 'enter', 'exit'}:
        raise ValueError('invalid edge guard or replay direction')
    ordered = sorted(events, key=lambda e: e['peak_frame'])
    for e in ordered:
        if any(type(e[k]) is not int for k in ('peak_frame', 'start_frame', 'end_frame')) or not (
                0 <= e['start_frame'] <= e['peak_frame'] < e['end_frame'] <= total_frames):
            raise ValueError('invalid animation frame interval')
    internal = [e for e in ordered if edge_seconds < e['peak_frame']/fps < total_frames/fps-edge_seconds]
    result = dict(status='unchanged', reason='no_internal_transition', total_frames=total_frames,
                  fps=fps, events=ordered, internal_events=internal, segments=[])
    if not internal:
        return result
    result.update(status='needs_confirmation', reason='unresolved_transition_direction')
    if any(not e.get('reliable') for e in internal):
        result['reason'] = 'uncertain_animation_boundary'
        return result
    if any(a['end_frame'] > b['start_frame'] for a, b in zip(internal, internal[1:])):
        result['reason'] = 'overlapping_animation_events'
        return result
    if len(internal) == 2 and single_role is None:
        cuts = [0, internal[0]['start_frame'], internal[1]['end_frame'], total_frames]
        roles = [('a', False), ('b', True), ('c', False)]
    elif len(internal) == 1 and single_role == 'enter':
        cuts = [0, internal[0]['start_frame'], total_frames]
        roles = [('a', False), ('b', True)]
    elif len(internal) == 1 and single_role == 'exit':
        cuts = [0, internal[0]['end_frame'], total_frames]
        roles = [('b', True), ('c', False)]
    else:
        if len(internal) > 2:
            result['reason'] = 'multiple_internal_transitions'
        return result
    if any(b <= a for a, b in zip(cuts, cuts[1:])):
        result['reason'] = 'empty_child_interval'
        return result
    result.update(status='ready', reason='replay_transition_partition',
                  segments=[dict(suffix=role, replay=replay, start_frame=start, end_frame=end)
                            for (role,replay),start,end in zip(roles,cuts,cuts[1:])])
    return result


def probe_video(path):
    data = json.loads(subprocess.check_output([
        'ffprobe','-v','error','-count_frames','-show_entries',
        'stream=codec_type,width,height,avg_frame_rate,nb_read_frames:format=duration',
        '-of','json',str(path)], text=True))
    videos = [s for s in data['streams'] if s['codec_type'] == 'video']
    if len(videos) != 1:
        raise ValueError('exactly one video stream required')
    v = videos[0]
    return dict(frame_count=int(v['nb_read_frames']), fps=float(Fraction(v['avg_frame_rate'])),
                width=v['width'], height=v['height'], duration=float(data['format']['duration']),
                has_audio=any(s['codec_type']=='audio' for s in data['streams']))


def scan_clip(path, templates, threshold=0.001):
    import cv2
    import numpy as np

    def prepare(image):
        ys = np.minimum(((np.arange(90)+.5)*image.shape[0]/90).astype(int), image.shape[0]-1)
        xs = np.minimum(((np.arange(160)+.5)*image.shape[1]/160).astype(int), image.shape[1]-1)
        return image[ys[:,None],xs[None,:],:3].astype(np.float32)/255

    if not templates or not math.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError('templates and valid MSE threshold required')
    prepared_templates = []
    for template in templates:
        image = cv2.imread(str(template))
        if image is None:
            raise ValueError(f'unreadable template: {template}')
        prepared_templates.append(prepare(image))
    prepared_templates = np.stack(prepared_templates)
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f'cannot decode {path}')
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps <= 0:
        capture.release()
        raise ValueError('invalid video frame rate')
    mse, red = [], []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            image = prepare(frame)
            mse.append(float(np.min(np.mean((prepared_templates-image)**2,axis=(1,2,3)))))
            b,g,r = image[:,:,0],image[:,:,1],image[:,:,2]
            red.append(float(((r>.5)&(r>g*1.7)&(r>b*1.7)).mean()))
    finally:
        capture.release()
    metadata = probe_video(path)
    if len(mse) != metadata['frame_count'] or abs(fps-metadata['fps']) > .001:
        raise ValueError('independent decode count/rate mismatch')
    hits = [i for i,value in enumerate(mse) if value <= threshold]
    events = []
    for group in group_hits(hits, max_gap=max(1,round(fps*.2))):
        event = expand_event(group,red,fps)
        event['best_frame'] = min(group,key=lambda i:mse[i])
        event['minimum_mse'] = mse[event['best_frame']]
        events.append(event)
    return dict(metadata=metadata, events=events, templates=[dict(path=str(p),sha256=digest(p)) for p in templates],
                mse_threshold=threshold, source_sha256=digest(path))


def render_bundle(source, parent, plan, output):
    source, output = Path(source).resolve(strict=True), Path(output)
    if not re.fullmatch(r'scene-[0-9]{4}', parent) or plan['status'] != 'ready':
        raise ValueError('ready base-scene partition required')
    metadata = probe_video(source)
    if metadata['frame_count'] != plan['total_frames'] or abs(metadata['fps']-plan['fps']) > .001:
        raise ValueError('plan does not match source video')
    ranges = plan['segments']
    if (not ranges or ranges[0]['start_frame'] != 0 or ranges[-1]['end_frame'] != metadata['frame_count']
            or any(a['end_frame'] != b['start_frame'] for a,b in zip(ranges,ranges[1:]))
            or any(s['end_frame']<=s['start_frame'] for s in ranges)):
        raise ValueError('ranges do not form a complete partition')
    if len({s['suffix'] for s in ranges}) != len(ranges) or any(s['suffix'] not in {'a','b','c'} for s in ranges):
        raise ValueError('invalid/duplicate child suffix')
    output.mkdir(parents=True,exist_ok=False)
    (output/'clips').mkdir();(output/'thumbnails').mkdir()
    original_sha = digest(source)
    children = []
    for segment in ranges:
        sid = parent+'-'+segment['suffix']
        clip = (output/'clips'/f'{sid}.mp4').resolve()
        thumbnail = (output/'thumbnails'/f'{sid}.jpg').resolve()
        start,end = segment['start_frame'],segment['end_frame']
        command = ['ffmpeg','-v','error','-nostdin','-i',str(source),'-map','0:v:0','-map','0:a?',
                   '-vf',f'trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS']
        if metadata['has_audio']:
            command += ['-af',f'atrim=start={start/metadata["fps"]:.9f}:end={end/metadata["fps"]:.9f},asetpts=PTS-STARTPTS']
        command += ['-c:v','libx264','-preset','veryfast','-crf','18','-pix_fmt','yuv420p',
                    '-vsync','0','-c:a','aac','-b:a','160k','-movflags','+faststart',str(clip)]
        subprocess.run(command,check=True)
        actual = probe_video(clip)
        if actual['frame_count'] != end-start or actual['has_audio'] != metadata['has_audio']:
            raise ValueError(f'rendered child frame/audio mismatch: {sid}')
        subprocess.run(['ffmpeg','-v','error','-nostdin','-i',str(clip),'-vf',
                        f'select=eq(n\\,{(end-start)//2}),scale=480:-2','-frames:v','1',str(thumbnail)],check=True)
        children.append(dict(segment,scene=sid,clip_path=str(clip),thumbnail_path=str(thumbnail),
                             frame_count=actual['frame_count'],clip_sha256=digest(clip),
                             thumbnail_sha256=digest(thumbnail)))
    if digest(source) != original_sha:
        raise ValueError('source changed during rendering')
    bundle = dict(schema_version=1,status='ready',parent=parent,source_path=str(source),
                  source_sha256=original_sha,source=metadata,plan=plan,segments=children)
    (output/'refinement.json').write_text(json.dumps(bundle,ensure_ascii=False,indent=2),encoding='utf-8')
    return bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clip',type=Path,required=True)
    parser.add_argument('--parent',required=True)
    parser.add_argument('--template',type=Path,action='append',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--threshold',type=float,default=.001)
    parser.add_argument('--single-role',choices=['enter','exit'])
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output exists; preserve it and choose a new run directory')
    scan = scan_clip(args.clip,args.template,args.threshold)
    plan = plan_segments(scan['metadata']['frame_count'],scan['metadata']['fps'],scan['events'],args.single_role)
    if plan['status'] == 'ready':
        render_bundle(args.clip,args.parent,plan,args.output)
    else:
        args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'scan.json').write_text(json.dumps(scan,ensure_ascii=False,indent=2),encoding='utf-8')
    (args.output/'plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(status=plan['status'],reason=plan['reason'],segments=plan['segments']),ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
