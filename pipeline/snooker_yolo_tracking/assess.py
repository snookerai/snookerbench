"""Flag uncertainty without deleting trajectories or asserting human ground truth."""
import argparse
import json
import math
from pathlib import Path

NAMES={
    'partial_shot':'缺少起点或终点的静止证据',
    'low_visibility':'运动段超过15%的帧为不可见估计',
    'suspected_occlusion_excursion':'疑似遮挡引起的小范围往返漂移，先不要当作有效击球',
}


def flags(shot,width,height):
    result=[]
    if not shot['p1_has_preceding_rest'] or not shot['ends_at_rest']: result.append('partial_shot')
    ratio=shot['model_estimated_frames']/max(1,shot['trajectory_frames'])
    if ratio>.15: result.append('low_visibility')
    xy=[(p['x'],p['y']) for p in shot['points']]
    diag=math.hypot(width,height)
    span=math.hypot(max(x for x,y in xy)-min(x for x,y in xy),max(y for x,y in xy)-min(y for x,y in xy))
    if ratio>.5 and shot['end_time_sec']-shot['start_time_sec']<1.5 and math.dist(xy[0],xy[-1])<diag*.01 and span<diag*.04:
        result.append('suspected_occlusion_excursion')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True);args=parser.parse_args()
    root=args.run/'tracking';items=[]
    for path in sorted(root.glob('segment-*/shots_v2/keypoints.json')):
        data=json.loads(path.read_text());name=path.parent.parent.name
        for shot in data['shots']:
            warnings=flags(shot,data['width'],data['height'])
            entry=dict(segment=name,shot_id=shot['shot_id'],flags=warnings,
                classification='review_only' if warnings else 'unreviewed_shot_candidate',
                source_keypoints=str(path),human_confirmed=False)
            items.append(entry)
    report=dict(total_motion_candidates=len(items),
        unreviewed_shot_candidates=sum(not i['flags'] for i in items),
        review_only=sum(bool(i['flags']) for i in items),items=items,flag_descriptions=NAMES,
        note='All candidates remain unreviewed; no trajectory or original candidate is deleted.')
    (root/'review_notes.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print(json.dumps({k:v for k,v in report.items() if k not in ('items','flag_descriptions')},ensure_ascii=False))


if __name__=='__main__': main()
