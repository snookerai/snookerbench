"""Read-only mapping of recorded human labels on the original frame timeline."""
import csv
import hashlib
import json
import math
import re
from pathlib import Path


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def read_scene_bounds(path,fps):
    with Path(path).open() as f:
        first=f.readline()
        if not first.startswith('Timecode List:'):f.seek(0)
        rows=list(csv.DictReader(f))
    result={};cursor=0
    for row in rows:
        sid=f"scene-{int(row['Scene Number']):04d}"
        a,b=int(row['Start Frame'])-1,int(row['End Frame'])
        if (sid in result or a!=cursor or b<=a
                or abs(float(row['Start Time (seconds)'])-a/fps)>.0011
                or abs(float(row['End Time (seconds)'])-b/fps)>.0011):
            raise ValueError('legacy CSV has inconsistent frame/time bounds')
        result[sid]=(a,b);cursor=b
    if not result:raise ValueError('empty legacy scene index')
    return result


def legacy_intervals(state,legacy_root,fps):
    root=Path(legacy_root).resolve();base=read_scene_bounds(root/'scenes.csv',fps)
    categories={c['id']:c for c in state['categories']}
    result=[]
    for sid,scene in state['scenes'].items():
        evidence=None
        if sid in base:a,b=base[sid]
        else:
            if not re.fullmatch(r'scene-\d{4,}-[a-z]',sid):raise ValueError(f'unknown legacy scene {sid}')
            raw=scene['clip_path'];marker='/replay_refinement/'
            if marker not in raw:raise ValueError(f'missing refinement path: {sid}')
            clip=(root/'replay_refinement'/raw.split(marker,1)[1]).resolve()
            if not clip.is_relative_to(root/'replay_refinement'):raise ValueError('refinement path outside legacy root')
            evidence=clip.parent.parent/'refinement.json'
            if not evidence.is_file():raise ValueError(f'missing refinement evidence: {sid}')
            data=json.loads(evidence.read_text());parent=data['parent']
            if parent not in base or parent!=sid.rsplit('-',1)[0]:raise ValueError('refinement parent mismatch')
            pa,pb=base[parent];source=data['source']
            if source['frame_count']!=pb-pa or not math.isclose(source['fps'],fps,abs_tol=.001):
                raise ValueError('refinement parent frame count/fps mismatch')
            matches=[s for s in data['segments'] if s['scene']==sid]
            if len(matches)!=1:raise ValueError('refinement child missing or duplicated')
            child=matches[0];start,end=child['start_frame'],child['end_frame']
            if (type(start) is not int or type(end) is not int or not 0<=start<end<=pb-pa):
                raise ValueError('invalid refinement child bounds')
            recorded=child.get('clip_path','')
            if (marker not in recorded or recorded.split(marker,1)[1]!=raw.split(marker,1)[1]
                    or child.get('frame_count')!=end-start or not clip.is_file()
                    or sha256(clip)!=child.get('clip_sha256')):
                raise ValueError(f'refinement child path/count/hash mismatch: {sid}')
            a,b=pa+start,pa+end
        label=scene.get('human_label');category=categories.get(label,{})
        human=(scene.get('last_source')=='human' and scene.get('review_status') in
               {'human_labeled','vlm_accepted','vlm_corrected'} and label is not None
               and scene.get('final_label')==label and category.get('scope')=='primary')
        replay=any(categories.get(cid,{}).get('name') in {'回放','精彩回放'} for cid in scene.get('auxiliary_labels',[]))
        result.append(dict(scene=sid,start_frame=a,end_frame=b,label=label,human_reviewed=human,
            has_replay=replay,legacy_updated_at=scene.get('updated_at'),
            refinement_evidence=str(evidence) if evidence else None,
            refinement_evidence_sha256=sha256(evidence) if evidence else None))
    result.sort(key=lambda x:x['start_frame'])
    if any(a['end_frame']>b['start_frame'] for a,b in zip(result,result[1:])):
        raise ValueError('overlapping legacy scene intervals')
    return result


def map_labels(segments,legacy,categories):
    ordered=sorted(legacy,key=lambda r:r['start_frame'])
    if any(a['end_frame']>b['start_frame'] for a,b in zip(ordered,ordered[1:])):
        raise ValueError('overlapping legacy scene intervals')
    rows=[]
    for segment in segments:
        a,b=segment['source_start_frame'],segment['source_end_frame_exclusive']
        if not 0<=a<b:raise ValueError('invalid new segment bounds')
        overlaps=[dict(r,overlap_start_frame=max(a,r['start_frame']),overlap_end_frame=min(b,r['end_frame']))
                  for r in ordered if r['start_frame']<b and a<r['end_frame']]
        row=dict(segment,label='',label_name='',label_origin='',label_locked=False,human_reviewed=False,
                 mapping_status='needs_review',mapping_reason='',legacy_overlaps=overlaps)
        if segment['kind']=='replay':
            row.update(label='回放',label_name='回放',label_origin='sequential_template_pair',label_locked=True,
                       mapping_status='algorithm_replay',mapping_reason='replay_exclusive')
        elif segment['kind']!='normal':row['mapping_reason']='uncertain_segment'
        else:
            labels={r['label'] for r in overlaps if r['human_reviewed'] and r['label'] in categories}
            covered=sum(r['overlap_end_frame']-r['overlap_start_frame'] for r in overlaps
                        if r['human_reviewed'] and r['label'] in categories)
            if any(r['has_replay'] for r in overlaps):row['mapping_reason']='legacy_replay_contaminated'
            elif len(labels)>1:row['mapping_reason']='conflicting_human_labels'
            elif covered!=b-a:row['mapping_reason']='incomplete_human_coverage'
            elif len(labels)==1:
                label=next(iter(labels))
                row.update(label=label,label_name=categories[label],label_origin='temporal_mapping_of_recorded_human_label',
                           mapping_status='inherited_human_label',mapping_reason='full_coverage_same_primary_label')
            else:row['mapping_reason']='no_human_label'
        rows.append(row)
    return rows
