"""Restore unresolved terminal events using existing same-camera observations.

Never replace a known event or borrow the next stroke's moving cue. Additional
cache measurements keep separate provenance; source_observations stay immutable.
"""
import copy
from event_routes import rest_event,observation,distance
from batch_checks import shot_ordinal


def confirmed_final_stroke(shot,shots,evidence):
    """A clip/list ending is not evidence that the frame has ended."""
    if not evidence or not evidence.get('evidence'):return None
    if shot.get('frame') is None or not shot.get('id'):return None
    if evidence.get('frame_completed') is not True or evidence.get('no_further_strokes') is not True:return None
    if evidence.get('shot_id')!=shot.get('id') or evidence.get('frame')!=shot.get('frame'):return None
    for other in shots:
        if other.get('frame')!=shot.get('frame') or other.get('id')==shot.get('id'):continue
        current_id, other_id = shot_ordinal(shot['id']), shot_ordinal(other.get('id'))
        if current_id is not None and other_id is not None and other_id > current_id:return None
        if other.get('strike_time_s') is not None and shot.get('strike_time_s') is not None and other['strike_time_s']>shot['strike_time_s']:return None
    return copy.deepcopy(evidence)


def repair_terminal(result,rows,search_end,final_stroke_evidence=None,static_tail_end=None):
    r=copy.deepcopy(result);nodes=r.get('points',[])
    audit=dict(checked=True,search_end_s=search_end,method='contiguous_static_support_and_bounded_cache_continuation')
    r['terminal_audit']=audit
    if not nodes:
        audit['status']='no_main_view_route';return r
    if nodes[-1].get('pixel') is not None:
        audit['status']='existing_terminal_preserved';return r
    track=copy.deepcopy(r.get('accepted_observations',[]))
    if not track:
        audit['status']='no_accepted_measurements';return r
    # Do not recognize an earlier pause before a retained collision or bank.
    after=max((p['time_s'] for p in nodes[1:-1] if p.get('time_s') is not None),default=track[0]['time_s'])
    end_before=track[-1]['time_s'];extra=[];rejected=[]
    candidate=rest_event(track,after)
    # If the next onset is unknown, only acquire further STATIC witnesses at
    # the current near-stationary tail. Never continue a moving trajectory here.
    if candidate['pixel'] is None and static_tail_end is not None:
        tail=track[-4:]
        if (len(tail)==4 and all(b['time_s']-a['time_s']<=.081 for a,b in zip(tail,tail[1:]))
                and all(distance(p['pixel'],tail[-1]['pixel'])<=2.8 for p in tail)):
            anchor=tail[-1]['pixel']
            for row in rows:
                t=row['time_s']
                if t<=end_before:continue
                if t>=min(static_tail_end,end_before+1) or row.get('view_eligible') is False:break
                cues=[b for b in row['balls'] if b['colour']=='cue_ball' and b.get('confidence',0)>=.5 and not b.get('proposal_method')]
                if len(cues)!=1 or t-track[-1]['time_s']>.081 or distance(cues[0]['pixel'],anchor)>2.8:break
                p=observation(row,cues[0]);extra.append(p);track.append(p)
                candidate=rest_event(track,after)
                if candidate['pixel'] is not None:break
            audit['static_only_extension']=True
    if candidate['pixel'] is None:
        for row in rows:
            t=row['time_s']
            if t<=end_before:continue
            if t>=search_end:break
            if row.get('view_eligible') is False:
                audit.update(termination='camera_interruption',camera_cut_s=t);break
            # Refuse ambiguous identities and disjoint reappearances.
            cues=[b for b in row['balls'] if b['colour']=='cue_ball' and b.get('confidence',0)>=.5]
            if len(cues)!=1:continue
            p=observation(row,cues[0]);dt=t-track[-1]['time_s']
            if dt>.4:
                audit.update(termination='unbridged_detection_gap');break
            speed=distance(track[-1]['pixel'],track[-2]['pixel'])/max(track[-1]['time_s']-track[-2]['time_s'],.01) if len(track)>1 else 0
            if distance(p['pixel'],track[-1]['pixel'])>max(20,3*speed*dt+5):
                rejected.append(dict(p,reason='discontinuous_terminal_identity'));continue
            extra.append(p);track.append(p)
            # Allow a full evidence window, instead of stopping after 8 samples.
        candidate=rest_event(track,after)
    audit.update(original_track_end_s=end_before,additional_observations=len(extra),rejected_observations=rejected)
    r['terminal_supplementary_observations']=extra
    if candidate['pixel'] is not None:
        candidate['name']=nodes[-1]['name'];candidate['time_semantics']='static_witness_not_exact_stop_instant'
        nodes[-1]=candidate;audit.update(status='restored',support_times_s=candidate['support_times_s'])
        end=max(candidate['support_times_s']);r['accepted_observations']=[p for p in track if p['time_s']<=end]
        allgaps=r.get('gaps',[])+[dict(window=[a['time_s'],b['time_s']],reasons=['missing_or_rejected_measurements']) for a,b in zip(track,track[1:]) if a['time_s']>=end_before and b['time_s']-a['time_s']>.081]
        outside=[g for g in allgaps if g['window'][0]>=candidate['time_s']]
        r['outside_stroke_gaps']=r.get('outside_stroke_gaps',[])+outside
        r['gaps']=[g for g in allgaps if g not in outside]
        r['blockers']=[b for b in r['blockers'] if b not in ('rest_unresolved','unresolved_observation_intervals')]
        if r['gaps']:r['blockers'].append('unresolved_observation_intervals')
    else:
        audit['status']='unresolved';r['accepted_observations']=track
        audit.setdefault('termination','available_window_exhausted')
        nodes[-1]['reason']=audit['termination']
        r['terminal_last_observation']=dict(copy.deepcopy(track[-1]),kind='last_observation',status='not_a_rest',training_mask=False)
        if (final_stroke_evidence and final_stroke_evidence.get('frame_completed') is True
                and final_stroke_evidence.get('no_further_strokes') is True
                and final_stroke_evidence.get('evidence') and track[-1]['time_s']>after):
            # User-authorized terminal convention, not a claim of immobility.
            nodes[-1]=dict(copy.deepcopy(track[-1]),name=nodes[-1]['name'],kind='rest',
                          status='last_observation_fallback',rest_confirmed=False,training_mask=False,
                          time_semantics='last_valid_observation_not_physical_stop',
                          final_stroke_evidence=copy.deepcopy(final_stroke_evidence))
            audit.update(status='final_stroke_fallback',final_stroke_evidence=copy.deepcopy(final_stroke_evidence))
            r['blockers']=[b for b in r['blockers'] if b!='rest_unresolved']
            r['blockers'].append('physical_rest_not_observed')
    r['complete_candidate']=not r.get('blockers')
    return r
