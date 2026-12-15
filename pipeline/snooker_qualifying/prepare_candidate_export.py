"""Attach provenance and supported adjacent labels to automatic new-video output."""
import argparse
import json
from pathlib import Path
from labels import link_next_colours,validate_shots
from scan_scores import save


def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True)
    p.add_argument('--delivery',default='delivery_fields');a=p.parse_args();b=a.base;out=b/a.delivery
    shots=json.loads((out/'shots.json').read_text())
    for i,s in enumerate(shots):
        s['adjacency_verified']=bool(i and s.get('strike_time_s') and shots[i-1].get('strike_time_s') and
            shots[i-1]['strike_time_s']<s['strike_time_s'])
        s['adjacency_evidence']='audited continuous scoring visit and consecutive source-motion strokes; automatic candidate'
        s['target_identification_method']='automatic_source_motion_contact_candidate_pending_visual_review'
        s['target_review_status']='pending_user_validation'
        if s['target_id']:s['target_uid']=f"{s['visit_id']}/{s['id']}/{s['target_id']}"
    link_next_colours(shots);assert not validate_shots(shots)
    save(out/'shots.json',shots)
    summary=json.loads((out/'summary.json').read_text())
    summary['linked_reds']=sum(s['next_colour_after_red'] is not None for s in shots)
    summary['causal_timing_brackets']=sum((s.get('strike_timing_evidence') or {}).get('lower_s') is not None for s in shots)
    save(out/'summary.json',summary)
    for s in shots:save(out/s['id']/'shot.json',s)


if __name__=='__main__':main()
