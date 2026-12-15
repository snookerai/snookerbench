"""Evidence-qualified shot labels. Scoring colour and first contact are distinct."""
from batch_checks import shot_ordinal, number

COLOURS = {1:'red',2:'yellow',3:'green',4:'brown',5:'blue',6:'pink',7:'black'}


def link_next_colours(shots):
    """Link only observed adjacent strokes; never infer over a skipped/missed shot."""
    for i, shot in enumerate(shots):
        shot['next_shot_id'] = None
        shot['next_colour_after_red'] = None
        shot['next_colour_status'] = 'not_red'
        if shot.get('ball_class') != 'red':
            continue
        shot['next_colour_status'] = 'end_of_observed_visit'
        if i+1 >= len(shots):
            continue
        nxt=shots[i+1]
        if nxt['visit_id'] != shot['visit_id']:
            shot['next_colour_status']='different_visit'
            continue
        if not nxt.get('adjacency_verified',False):
            shot['next_colour_status']='intervening_stroke_not_excluded'
            continue
        current_id, next_id = shot_ordinal(shot['id']), shot_ordinal(nxt['id'])
        if (current_id is not None and next_id is not None and next_id != current_id + 1
                or shot.get('frame') != nxt.get('frame')
                or number(shot.get('strike_time_s')) and number(nxt.get('strike_time_s'))
                and nxt['strike_time_s'] <= shot['strike_time_s']):
            shot['next_colour_status']='intervening_stroke_not_excluded'
            continue
        shot['next_shot_id']=nxt['id']
        if nxt.get('target_colour') not in set(COLOURS.values())-{'red'}:
            shot['next_colour_status']='next_target_unresolved'
            continue
        if nxt.get('target_evidence_status') != 'observed':
            shot['next_colour_status']='next_target_unresolved'
            continue
        shot['next_colour_after_red']=nxt['target_colour']
        shot['next_colour_status']='observed_next_stroke'
    return shots


def validate_shots(shots):
    errors=[]
    seen=set()
    for shot in shots:
        if shot['id'] in seen:errors.append((shot['id'],'duplicate_id'))
        seen.add(shot['id'])
        if shot.get('pre_image_time_s') is not None:
            if not number(shot.get('strike_time_s')):
                errors.append((shot['id'],'input_strike_unresolved'))
            elif not number(shot['pre_image_time_s']) or shot['pre_image_time_s']>=shot['strike_time_s']:
                errors.append((shot['id'],'future_input'))
        for name in ['cue_track','target_track']:
            ps=shot.get(name,[])
            if any(a['time_s']>=b['time_s'] for a,b in zip(ps,ps[1:])):
                errors.append((shot['id'],name+'_nonmonotonic'))
        if shot.get('next_colour_after_red') is not None and shot.get('next_colour_status')!='observed_next_stroke':
            errors.append((shot['id'],'unsupported_next_colour'))
    return errors
