"""First-pass screen of one scored prediction (from the paper's pass-review stage).

Reason strings were translated to English codes; the decision logic is unchanged.
"""
import math

from snookerbench.eval.route_quality import project, segment_distance


def screening(score, prediction, context=None):
    if not score['valid'] or not prediction:
        return dict(status='fail', reasons=['invalid_output'], stop_mse_px2=None)
    stop = score['legacy']['endpoints']['stop']
    mse = (stop['dx'] ** 2 + stop['dy'] ** 2) / 2
    if not math.isfinite(mse):
        raise ValueError('Non-finite stop error')
    required = [('in_table', 'in_table'), ('first_contact', 'first_contact')]
    if 'cushion' in prediction['point_types']:
        required.append(('cushion', 'cushion'))
    failed, unknown = [], []
    for key, title in required:
        check = score['physics'][key]
        if check['applicable'] and check['passed'] is False:
            failed.append(title + '_failed')
        elif not check['applicable'] or check['passed'] is not True:
            unknown.append(title + '_unassessable')
    if any(kind in {'turn', 'ball_contact'} for kind in prediction['point_types'][2:-1]):
        unknown.append('secondary_event_needs_review')
    contact = score['physics']['first_contact']
    if context and contact.get('passed') and context.get('cue'):
        points = project([[x*1.92, y*1.08] for x,y in prediction['points']],
                         context['calibration']['homography'])
        target = contact['matched_target']['table']
        for ball in context.get('balls', []):
            if math.dist(ball['table'], target) < 1e-5:
                continue
            radius = context['cue']['radius'] + ball['radius']
            tolerance = max(8, radius*.35)
            if any(segment_distance(a,b,ball['table'])[0] < radius-tolerance
                   for a,b in zip(points[1:],points[2:])):
                unknown.append('route_passes_near_other_ball')
                break
    tangent = score.get('collision_tangent') or {}
    recorded_target = (context or {}).get('target_table')
    same_target = (bool(recorded_target) and contact.get('passed') is True and
                   math.dist(contact['matched_target']['table'], recorded_target) <= 15)
    tangent_warning = (same_target and tangent.get('error_degrees') is not None and
                       tangent['error_degrees'] > 90)
    if tangent_warning:
        unknown.append('departure_on_reverse_side_of_tangent')
    return dict(status='fail' if failed else 'review' if unknown else 'pass',
                reasons=failed + unknown, stop_mse_px2=mse,
                tangent_warning=bool(tangent_warning))


def automatic(screen, rmse):
    if screen['status'] == 'fail':
        return 'fail'
    if screen['stop_mse_px2'] > rmse * rmse:
        return 'fail'
    return screen['status']
