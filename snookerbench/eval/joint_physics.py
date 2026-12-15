"""Joint physical-geometry decision (PredPass): no reference stop or departure similarity."""
import math

POLICY = dict(id='joint-first-contact-cushion-geometry-v2', p2_px=20,
              tangent_degrees=90, require_in_table=True,
              contact_reference_fallback_is_pass=False,
              cushion_point_gate='real_points_more_than_3', no_declared_cushion='not_applicable',
              denominator='P2-eligible predictions, unknown is not pass')


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def combine(values):
    if False in values:
        return False
    return True if all(x is True for x in values) else None


def real_point_count(item):
    pred=item.get('prediction') or {}
    points=pred.get('points')
    if not isinstance(points,list):return None
    n=len(points)
    types=pred.get('point_types')
    if isinstance(types,list) and len(types)==n:
        while n and types[n-1]=='padding' and points[n-1]==[0,0]:n-=1
        if 'padding' in types[:n]:return None
    return n if n>=3 else None


def decision(item):
    f = item.get('feature') or {}
    valid = f.get('valid') is True
    eligible = finite(f.get('p2_px')) and f['p2_px'] <= POLICY['p2_px']
    reasons = []
    contact = f.get('contact_passed')
    if contact is False and f.get('reference_contact_passed') is not True:
        contact = None
        reasons.append('contact_detector_not_supported_by_reference_selfcheck')
    elif contact is False:
        reasons.append('first_contact_geometry_conflict')
    elif contact is not True:
        contact = None
        reasons.append('first_contact_geometry_unavailable')
    angle, forward = f.get('collision_angle_degrees'), f.get('collision_forward_incidence')
    tangent = None
    if forward is False:
        tangent = False
        reasons.append('departing_incidence')
    elif finite(angle) and angle > POLICY['tangent_degrees']:
        tangent = False
        reasons.append('reverse_tangent_direction')
    elif finite(angle) and forward is True:
        tangent = True
    else:
        reasons.append('collision_direction_unavailable')
    first = combine([contact, tangent])
    point_count=real_point_count(item)
    required = False if point_count==3 else f.get('cushion_required') if point_count is not None else None
    cushion = f.get('cushion_passed') if required is True else None
    if required is True and cushion is False:
        reasons.append('declared_cushion_geometry_conflict')
    elif required is True and cushion is not True:
        cushion = None
        reasons.append('declared_cushion_geometry_unavailable')
    elif required is not True and required is not False:
        reasons.append('cushion_applicability_unavailable')
    inside = f.get('inside')
    if inside is False:
        reasons.append('outside_table')
    elif inside is not True:
        inside = None
        reasons.append('table_evidence_unavailable')
    checks = [valid, inside, first, cushion if required is True else True if required is False else None]
    result = combine(checks)
    if not valid:
        reasons.insert(0, 'invalid_output')
    if not eligible:
        reasons.insert(0, 'outside_P2_eligible_subset')
    return dict(eligible=eligible, status='ineligible' if not eligible else
                'pass' if result is True else 'fail' if result is False else 'review',
                reasons=reasons, first_contact=first, contact_geometry=contact,
                collision_direction=tangent, in_table=inside,
                point_count=point_count, cushion_applicable=required, cushion=cushion,
                cushion_not_applicable_reason='three_point_route' if point_count==3 else 'no_declared_cushion' if required is False else None,
                no_cushion_is_not_a_cushion_pass=required is False)


def summarize(decisions):
    eligible = [d for d in decisions if d['eligible']]
    counts = {k: sum(d['status'] == k for d in eligible) for k in ['pass', 'fail', 'review']}
    n, total = len(eligible), len(decisions)
    judged = counts['pass'] + counts['fail']
    return dict(total=total, p2_eligible=n, passed=counts['pass'], failed=counts['fail'],
                unknown=counts['review'], judged=judged,
                conditional_rate=counts['pass'] / n if n else None,
                full_rate=counts['pass'] / total if total else None,
                judged_rate=counts['pass'] / judged if judged else None,
                coverage=judged / n if n else None,
                no_declared_cushion=sum(d['cushion_applicable'] is False for d in eligible),
                cushion_applicable=sum(d['cushion_applicable'] is True for d in eligible),
                three_point_routes=sum(d['point_count']==3 for d in eligible),
                longer_routes=sum(d['point_count'] is not None and d['point_count']>3 for d in eligible))
