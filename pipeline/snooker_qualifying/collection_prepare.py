"""Freeze automatically checked high-score candidates; never label them human reviewed."""
import argparse,json,re
from pathlib import Path
from scan_scores import save
from collection_visits import extract_visits


def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);a=p.parse_args();b=a.base.resolve()
    cfg=json.loads((b/'config.json').read_text());states=json.loads((b/'ocr/states.json').read_text());rows=json.loads((b/'ocr/rows.json').read_text())
    candidates,rejected=extract_visits(states,rows,cfg.get('minimum_break',50))
    calibration=json.loads((b/'source_scan/camera_calibration.json').read_text());scan=json.loads((b/'source_scan/summary.json').read_text())
    names=re.split(r'\s*-\s*2026',cfg['match_title'],maxsplit=1)[0].split(' vs ')
    visits=[]
    if calibration['status']=='automatic_consistent_main_view' and len(names)==2:
        for i,c in enumerate(candidates):
            vid=f'visit-{i+1:03d}-{re.sub("[^A-Za-z0-9]+","_",names[c["side"]]).strip("_")}-break{c["points"]}'
            dest=b/'visits'/vid;dest.mkdir(parents=True,exist_ok=True)
            events=c['events'];lo=max(0,events[0]['previous_score_time_s']-1)
            # Extend to the first documented opponent turn, never blindly into a later stroke.
            last=events[-1]['score_time_s']
            boundary=next((r['originalTimeS'] for r in rows if r['originalTimeS']>last and r.get('activeSide')==1-c['side']),scan['duration_s'])
            hi=min(scan['duration_s'],boundary,last+12)
            job=dict(source=cfg['source'],source_sha256=cfg.get('source_sha256'),ball_model=cfg['ball_model'],
                table_corners=calibration['corners'],view_min_iou=calibration['view_min_iou'],player=names[c['side']],
                frame=cfg['frame'],visit_id=cfg['collection_id']+'/'+vid,match=cfg['match_title'],windows=[[lo,hi]],
                frame_source_start_s=0,frame_source_end_s=scan['duration_s'],score_events=events,
                score_audit=dict(approved_for_window_processing=True,reviewer='automatic_two_model_temporal_gate',
                    human_reviewed=False,training_truth_certified=False,observed_break_points=c['points'],
                    scope='automatic candidate processing only; not independent human verification',
                    evidence=str(b/'ocr/states.json'),end_reason=c['end_reason']),
                collection_provenance=dict(input_clip=cfg['source'],long_video=cfg['long_video'],segment_id=cfg['segment_id'],
                    actual_source_start_s=cfg['actual_source_start_s'],source_time_offset_s=scan['source_time_offset_s'],
                    mapping='long_video_time_s = source_time_offset_s + local_time_s',receipt=cfg['receipt']))
            # Segmented clip EOF is NOT proof of the frame's final stroke.
            save(dest/'config.json',job);visits.append(dict(id=vid,path=str(dest),points=c['points'],side=c['side'],window=[lo,hi]))
    disposition=('ready_candidates' if visits else 'needs_calibration_or_name_review' if candidates else 'no_verified_50plus_candidate')
    save(b/'prepared_visits.json',dict(status=disposition,visits=visits,candidate_count=len(candidates),
        rejected_sequences=rejected,calibration_status=calibration['status'],human_reviewed=False,training_eligible=False))
    print(json.dumps(dict(status=disposition,visits=len(visits),candidates=len(candidates))),flush=True)


if __name__=='__main__':main()
