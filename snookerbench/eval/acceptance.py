"""Reference-conditioned acceptance screen (Condition Pass), frozen as in the paper.

The stop/departure tolerances were calibrated on human labels from calibration frames
only (reference-acceptance-v3-physics-20261112) and are frozen here. A "pass" is
agreement with the observed reference under these tolerances, not proof of an
optimal plan or full dynamics; alternative routes outside them become "review".
"""
import math

from snookerbench.eval import route_quality as geometry

VERSION = 'reference-acceptance-v3-physics-20261112'
LIMITS = dict(p2_px=20, start_px=10)
POLICY = dict(stop_rmse_px=200, departure_degrees=60)


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def classify(feature, policy):
    failures, pending, warnings = [], [], []
    if not feature.get('valid'):
        failures.append('invalid_output')
    if not finite(feature.get('p2_px')) or feature['p2_px'] > LIMITS['p2_px']:
        failures.append('p2_outside_gate')
    if not finite(feature.get('start_px')) or feature['start_px'] > LIMITS['start_px']:
        failures.append('start_not_localized')
    if feature.get('inside') is False:
        failures.append('outside_table')
    elif feature.get('inside') is not True:
        pending.append('table_evidence_missing')
    # An inventory/envelope that rejects the observed reference is not a
    # reliable basis for rejecting the predicted contact. P2 still has to
    # agree with the reference; this is NOT a claim of independently proven
    # contact dynamics or a reason to change the original geometry metric.
    if feature.get('reference_contact_passed') is True and feature.get('contact_passed') is False:
        failures.append('trusted_contact_conflict')
    elif feature.get('contact_passed') is not True:
        warnings.append('reference_contact_anchor')
    if feature.get('cushion_required'):
        if feature.get('cushion_passed') is False:
            failures.append('cushion_geometry_conflict')
        elif feature.get('cushion_passed') is not True:
            pending.append('cushion_evidence_missing')
    if feature.get('secondary_unverified'):
        pending.append('secondary_event_unverified')
    if feature.get('tangent_warning'):
        warnings.append('spin_dependent_tangent_diagnostic')
    # Reference proximity and an unreliable inventory must not bypass the
    # collision-direction screen. This is a conservative eligibility gate:
    # reverse/unknown directions require review, not a claim that every spin
    # state is impossible. <=90 degrees is necessary here, never sufficient.
    collision_angle=feature.get('collision_angle_degrees')
    if not finite(collision_angle):
        pending.append('collision_direction_unavailable')
    elif feature.get('collision_forward_incidence') is not True:
        pending.append('collision_incidence_unverified')
    elif collision_angle>90:
        pending.append('collision_reverse_direction')
    if policy is None:
        pending.append('no_supported_calibration')
    else:
        if not finite(feature.get('stop_rmse_px')) or feature['stop_rmse_px'] > policy['stop_rmse_px']:
            pending.append('stop_outside_reference_zone')
        if not finite(feature.get('departure_degrees')) or feature['departure_degrees'] > policy['departure_degrees']:
            pending.append('departure_differs_from_reference')
    return dict(status='fail' if failures else 'review' if pending else 'pass',
                reasons=failures+pending, warnings=warnings)


def extract_feature(row,item,context,reference_physics):
    prediction=item.get('prediction'); valid=bool(prediction)
    tangent=item.get('tangent') or {}
    points=[[x*1.92,y*1.08] for x,y in prediction['points']] if valid else []
    result=dict(valid=valid,p2_px=item.get('p2_distance_px'),start_px=None,
        stop_rmse_px=None,departure_degrees=None,inside=item['physics']['in_table'].get('passed'),
        cushion_required=valid and 'cushion' in prediction['point_types'],
        cushion_passed=item['physics']['cushion'].get('passed'),
        contact_passed=item['physics']['first_contact'].get('passed'),
        contact_reason=item['physics']['first_contact'].get('reason'),
        reference_contact_passed=reference_physics['first_contact'].get('passed'),
        reference_contact_reason=reference_physics['first_contact'].get('reason'),
        secondary_unverified=False,tangent_warning=item['screen'].get('tangent_warning',False),
        collision_angle_degrees=tangent.get('error_degrees') if tangent.get('eligible') else None,
        collision_forward_incidence=tangent.get('forward_incidence'),
        collision_direction_reason=tangent.get('reason'))
    if not valid:
        return result
    result['start_px']=math.dist(points[0],row['points_px'][0])
    result['stop_rmse_px']=math.dist(points[-1],row['points_px'][-1])/math.sqrt(2)
    if context.get('calibration',{}).get('valid'):
        ref=geometry.project(row['points_px'],context['calibration']['homography'])
        pred=geometry.project(points,context['calibration']['homography'])
        angle=geometry.signed_angle(geometry.delta(ref[2],ref[1]),geometry.delta(pred[2],pred[1]))
        result['departure_degrees']=abs(angle) if angle is not None else None
    for i,kind in enumerate(prediction['point_types'][2:-1],2):
        if kind in {'turn','ball_contact'}:
            supported=(i<len(row['point_types'])-1 and row['point_types'][i]==kind
                       and math.dist(points[i],row['points_px'][i])<=40)
            if not supported:
                result['secondary_unverified']=True
    return result
