"""Post-hoc route similarity and three necessary geometric checks, never a reward."""
import math
import statistics
from snookerbench.eval import metrics

PROFILE='similarity-geometry-v2'
POLICY=dict(resample_points=64,table_width=1000,table_length=2000,
    table_margin=15,outer_boundary_cushion_band=75,normal_motion_tolerance=3,
    contact_absolute_tolerance=8,contact_relative_tolerance=.35,
    start_radius_multiplier=1.5,angle_thresholds=[5,10,20])
TANGENT_POLICY=dict(min_angle_from_normal_degrees=3,reverse_threshold_degrees=90)


def chamfer(a,b):
    if not a or not b:raise ValueError('Empty path')
    return (sum(min(math.dist(x,y) for y in b) for x in a)/len(a)
            +sum(min(math.dist(y,x) for x in a) for y in b)/len(b))/2


def project(points,h):
    result=[]
    for x,y in points:
        d=h[2][0]*x+h[2][1]*y+h[2][2]
        if abs(d)<1e-9:raise ValueError('Point projects to infinity')
        p=[(h[i][0]*x+h[i][1]*y+h[i][2])/d for i in (0,1)]
        if not all(math.isfinite(v) for v in p):raise ValueError('Nonfinite table projection')
        result.append(p)
    return result


def check(passed=None,reason='',applicable=True,**details):
    return dict(applicable=applicable,passed=passed,reason=reason,**details)


def delta(a,b):return [a[i]-b[i] for i in (0,1)]
def dot(a,b):return sum(x*y for x,y in zip(a,b))


def segment_distance(a,b,p):
    v=delta(b,a);length=dot(v,v)
    t=max(0.,min(1.,dot(delta(p,a),v)/length)) if length>1e-12 else 0.
    return math.dist([a[i]+t*v[i] for i in (0,1)],p),t


def first_contact(points,context,declared_target=None):
    if not context.get('inventory_supported') or not context.get('legal_balls') or not context.get('cue'):
        return check(reason='insufficient_pre_strike_ball_evidence',applicable=False)
    legal=context['legal_balls']
    if declared_target is not None:
        try:
            centre=declared_target['center'];colour=declared_target['colour']
            if not isinstance(centre,list) or len(centre)!=2 or any(type(x) not in (int,float) or not math.isfinite(x) or not 0<=x<=1000 for x in centre):
                raise ValueError('Invalid declared target')
            position=project(metrics.pixels([centre]),context['calibration']['homography'])[0]
            matches=sorted([(math.dist(position,b['table']),b) for b in legal if b['colour']==colour],key=lambda x:x[0])
        except (KeyError,TypeError,ValueError):return check(False,'invalid_declared_shot_target')
        if not matches or matches[0][0]>max(8,1.5*matches[0][1]['radius']):
            return check(False,'declared_shot_target_not_at_observed_legal_ball')
        if len(matches)>1 and matches[1][0]-matches[0][0]<3:
            return check(reason='declared_shot_target_identity_ambiguous',applicable=False)
        legal=[matches[0][1]]
    start,contact=points[:2];cue=context['cue'];start_error=math.dist(start,cue['table'])
    if start_error>max(8,POLICY['start_radius_multiplier']*cue['radius']):
        return check(False,'start_not_at_observed_cue_ball',start_error_table=start_error)
    incoming=delta(contact,start)
    if math.hypot(*incoming)<1e-6:return check(False,'degenerate_first_segment')
    candidates=[]
    for ball in legal:
        radius=cue['radius']+ball['radius']
        tolerance=max(POLICY['contact_absolute_tolerance'],radius*POLICY['contact_relative_tolerance'])
        gap=abs(math.dist(contact,ball['table'])-radius)
        if gap<=tolerance:
            candidates.append((gap,ball,radius,tolerance))
    if not candidates:return check(False,'P2_not_on_any_legal_target_contact_envelope')
    failures=[]
    for gap,ball,radius,tolerance in sorted(candidates,key=lambda x:x[0]):
        normal=delta(ball['table'],contact)
        if dot(incoming,normal)<=0:
            failures.append('P2_on_departing_side_of_target');continue
        d,t=segment_distance(start,contact,ball['table'])
        if d<radius-tolerance:
            failures.append('first_segment_passes_through_target_before_P2');continue
        blocked=False
        for other in context.get('balls',[]):
            if math.dist(other['table'],ball['table'])<1e-5:continue
            obstacle_radius=cue['radius']+other['radius']
            # Initially touching/overlapping detections are not enough evidence
            # for deciding touching-ball legality from a single route.
            if math.dist(start,other['table'])<obstacle_radius:
                return check(reason='initial_touching_ball_or_ambiguous_detection',applicable=False)
            d,t=segment_distance(start,contact,other['table'])
            obstacle_tolerance=max(POLICY['contact_absolute_tolerance'],obstacle_radius*POLICY['contact_relative_tolerance'])
            if 1e-5<t<1-1e-5 and d<obstacle_radius-obstacle_tolerance:
                failures.append('another_detected_ball_intersects_before_P2');blocked=True;break
        if not blocked:
            return check(True,'contact_envelope_approach_and_observed_obstacles_pass',
                matched_target=ball,contact_residual_table=gap,radius_sum_table=radius,tolerance_table=tolerance)
    return check(False,failures[0] if failures else 'no_legal_first_contact_candidate')


def cushions(points,types):
    indices=[i for i,t in enumerate(types) if t=='cushion']
    if not indices:return check(reason='no_declared_cushion',applicable=False,events=0)
    events=[]
    for i in indices:
        if not 1<i<len(points)-1:return check(False,'invalid_cushion_slot',events=len(indices))
        p=points[i]
        sides=sorted([(abs(p[0]),'left',[1,0]),(abs(1000-p[0]),'right',[-1,0]),
                      (abs(p[1]),'top',[0,1]),(abs(2000-p[1]),'bottom',[0,-1])])
        distance,side,normal=sides[0]
        if distance>POLICY['outer_boundary_cushion_band']:
            return check(False,'declared_cushion_far_from_any_boundary',events=len(indices),failed_point=i+1)
        incoming=delta(p,points[i-1]);outgoing=delta(points[i+1],p)
        if min(math.hypot(*incoming),math.hypot(*outgoing))<1e-6:
            return check(False,'degenerate_cushion_segment',events=len(indices),failed_point=i+1)
        a=dot(incoming,normal);b=dot(outgoing,normal);t=POLICY['normal_motion_tolerance']
        if a>t or b<-t:
            return check(False,'incoming_or_outgoing_direction_inconsistent_with_rail',
                events=len(indices),failed_point=i+1,side=side,inward_components=[a,b])
        if abs(a)<=t and abs(b)<=t:
            return check(reason='near_tangent_contact_is_not_decidable',applicable=False,events=len(indices))
        if sides[1][0]<POLICY['outer_boundary_cushion_band'] and abs(sides[1][0]-distance)<15:
            return check(reason='corner_or_pocket_jaw_contact_ambiguous',applicable=False,events=len(indices))
        events.append(dict(point=i+1,side=side,distance_to_outer_edge=distance,inward_components=[a,b]))
    return check(True,'all_declared_cushions_near_boundary_and_return_inward',events=events)


def physical_checks(prediction,context):
    unavailable={k:check(reason='calibration_unavailable',applicable=False) for k in ['in_table','cushion','first_contact']}
    if not context or not context.get('calibration',{}).get('valid'):return unavailable
    try:
        image_points=metrics.pixels(metrics.valid_points(prediction))
        points=project(image_points,context['calibration']['homography'])
    except ValueError:
        return dict(in_table=check(False,'invalid_or_missing_prediction'),
            cushion=check(reason='no_valid_typed_route',applicable=False),
            first_contact=check(False,'invalid_or_missing_prediction') if context.get('inventory_supported') else
                          check(reason='insufficient_pre_strike_ball_evidence',applicable=False))
    margin=POLICY['table_margin']
    inside=all(-margin<=x<=1000+margin and -margin<=y<=2000+margin for x,y in points)
    return dict(in_table=check(inside,'all_vertices_inside_outer_boundary' if inside else 'point_outside_outer_table_boundary',margin_table=margin),
        cushion=cushions(points,prediction['point_types']) if metrics.valid_types(prediction) else
                check(reason='point_types_unavailable',applicable=False),
        first_contact=first_contact(points,context,prediction.get('shot_target')))


def signed_angle(a,b):
    if min(math.hypot(*a),math.hypot(*b))<1e-6:return None
    return math.degrees(math.atan2(a[0]*b[1]-a[1]*b[0],dot(a,b)))


def collision_tangent(prediction, context, target_direction):
    """Compare directed post-contact motion with the ideal stun tangent."""
    result=dict(eligible=target_direction is not None,error_degrees=None,forward_incidence=None)
    if target_direction is None:
        return dict(result,reason='target_direction_unavailable')
    if not metrics.valid_types(prediction):
        return dict(result,reason='invalid_or_missing_prediction')
    try:
        points=project(metrics.pixels(prediction['points'][:3]),context['calibration']['homography'])
    except ValueError:
        return dict(result,reason='invalid_table_projection')
    incoming=delta(points[1],points[0])
    outgoing=delta(points[2],points[1])
    incoming_length=math.hypot(*incoming)
    if incoming_length<1e-6:
        return dict(result,reason='zero_length_incoming')
    normal_component=dot(incoming,target_direction)
    result['forward_incidence']=normal_component>0
    ideal=[v-normal_component*n for v,n in zip(incoming,target_direction)]
    min_tangent_fraction=math.sin(math.radians(TANGENT_POLICY['min_angle_from_normal_degrees']))
    if math.hypot(*ideal)/incoming_length<=min_tangent_fraction:
        return dict(result,reason='near_normal_incidence')
    angle=signed_angle(ideal,outgoing)
    if angle is None:
        return dict(result,reason='zero_length_departure')
    return dict(result,error_degrees=abs(angle),reason='conditional_on_recorded_target')


def summarize_collision_tangent(scores):
    angles=[s['error_degrees'] for s in scores if s['error_degrees'] is not None]
    incidence=[s['forward_incidence'] for s in scores if s['forward_incidence'] is not None]
    reverse=TANGENT_POLICY['reverse_threshold_degrees']
    return dict(total=len(scores),eligible=sum(s['eligible'] for s in scores),n=len(angles),
        mean_error_degrees=metrics.mean(angles),
        median_error_degrees=statistics.median(angles) if angles else None,
        reverse_direction=sum(a>reverse for a in angles),
        incidence_n=len(incidence),non_forward_incidence=incidence.count(False))


def separation(row,prediction,context,physical):
    result=dict(eligible=False,error_degrees=None,reason='conditional_target_or_direction_not_supported')
    if not context or not context.get('angle_supported') or not row.get('event_supported'):
        return result
    if not context.get('calibration',{}).get('valid'):return result
    result['eligible']=True
    try:points=project(metrics.pixels(metrics.valid_points(prediction)),context['calibration']['homography'])
    except ValueError:return dict(result,reason='invalid_or_missing_prediction')
    contact=physical['first_contact'];target=context.get('target_table')
    if not target or not contact.get('passed') or math.dist(contact['matched_target']['table'],target)>15:
        return dict(result,reason='model_target_not_established_as_recorded_target')
    q=context['target_line_table'];outgoing=delta(q[1],q[0])
    truth=project(row['points_px'],context['calibration']['homography'])
    predicted=signed_angle(outgoing,delta(points[2],points[1]))
    reference=signed_angle(outgoing,delta(truth[2],truth[1]))
    if predicted is None or reference is None:return dict(result,reason='zero_length_direction')
    return dict(eligible=True,error_degrees=abs((predicted-reference+180)%360-180),
                predicted_signed_degrees=predicted,reference_signed_degrees=reference,
                reason='recorded_target_conditional_initial_segment_proxy')


def score(row,prediction,context):
    legacy=metrics.score_one(row,prediction);physical=physical_checks(prediction,context)
    result=dict(valid=legacy['valid'],physics=physical,chamfer_px=None,
                separation=separation(row,prediction,context,physical))
    if legacy['valid']:
        a=metrics.resample(row['points_px'],64);b=metrics.resample(metrics.pixels(prediction['points']),64)
        result['chamfer_px']=chamfer(a,b)
    return dict(legacy=legacy,**result)


def summarize(rows,scores):
    n=len(rows);good=[s for s in scores if s['valid']]
    physical={}
    for key in ['in_table','cushion','first_contact']:
        checked=[s['physics'][key] for s in scores if s['physics'][key]['applicable']]
        yes=sum(s['passed'] is True for s in checked);no=sum(s['passed'] is False for s in checked)
        physical[key]=dict(yes=yes,no=no,judged=yes+no,total=n,not_evaluated=n-yes-no,
                          pass_rate=yes/(yes+no) if yes+no else None)
    angles=[s['separation']['error_degrees'] for s in scores if s['separation']['error_degrees'] is not None]
    eligible=sum(s['separation']['eligible'] for s in scores)
    result=dict(total=n,valid=len(good),chamfer=dict(mean_px=metrics.mean([s['chamfer_px'] for s in good]),n=len(good),total=n),
        physics=physical,separation=dict(mean_error_degrees=metrics.mean(angles),n=len(angles),eligible=eligible,total=n,
            pass_rates={str(t):sum(a<=t for a in angles)/eligible if eligible else None for t in POLICY['angle_thresholds']}))
    if scores and 'collision_tangent' in scores[0]:
        result['collision_tangent']=summarize_collision_tangent([s['collision_tangent'] for s in scores])
    return result
