"""Reference-trajectory agreement, in original image pixels. No RL rewards."""
import math

CANVAS=(1920,1080)
DIAGONAL=math.hypot(*CANVAS)
TYPES={'start','first_contact','cushion','ball_contact','turn','stop'}
THRESHOLDS=(20,40,80)


def valid_points(value):
    points=value.get('points') if isinstance(value,dict) else None
    if not isinstance(points,list) or not 3<=len(points)<=64:
        raise ValueError('Expected 3–64 ordered points')
    for xy in points:
        if not isinstance(xy,list) or len(xy)!=2 or any(type(v) not in (int,float) or
                not math.isfinite(v) or not 0<=v<=1000 for v in xy):
            raise ValueError('Coordinates must be finite pairs in [0,1000]')
    return points


def valid_types(value):
    try:points=valid_points(value)
    except ValueError:return False
    types=value.get('point_types')
    return (isinstance(types,list) and len(types)==len(points) and
            all(isinstance(t,str) and t in TYPES for t in types) and
            types[0]=='start' and types[1]=='first_contact' and types[-1]=='stop' and
            all(t in {'cushion','ball_contact','turn'} for t in types[2:-1]))


def pixels(points):return [[x*CANVAS[0]/1000,y*CANVAS[1]/1000] for x,y in points]
def distance(a,b):return math.hypot(a[0]-b[0],a[1]-b[1])
def mean(values):return sum(values)/len(values) if values else None


def resample(points,count=64):
    if count<2 or not points:raise ValueError('Need a path and at least two samples')
    clean=[list(points[0])]
    for p in points[1:]:
        if distance(p,clean[-1])>1e-12:clean.append(list(p))
    if len(clean)==1:return [clean[0][:] for _ in range(count)]
    cumulative=[0.]
    for a,b in zip(clean,clean[1:]):cumulative.append(cumulative[-1]+distance(a,b))
    output=[];j=1
    for i in range(count):
        s=cumulative[-1]*i/(count-1)
        while j<len(clean)-1 and cumulative[j]<s:j+=1
        f=(s-cumulative[j-1])/(cumulative[j]-cumulative[j-1])
        output.append([clean[j-1][k]+f*(clean[j][k]-clean[j-1][k]) for k in (0,1)])
    return output


def frechet(a,b):
    if not a or not b:raise ValueError('Empty path')
    previous=[]
    for i,x in enumerate(a):
        current=[]
        for j,y in enumerate(b):
            d=distance(x,y)
            if i==0 and j==0:v=d
            elif i==0:v=max(d,current[j-1])
            elif j==0:v=max(d,previous[j])
            else:v=max(d,min(previous[j],previous[j-1],current[j-1]))
            current.append(v)
        previous=current
    return previous[-1]


def angle(a,b,c,d):
    u=[b[k]-a[k] for k in (0,1)];v=[d[k]-c[k] for k in (0,1)]
    norm=math.hypot(*u)*math.hypot(*v)
    if math.hypot(*u)<1e-6 or math.hypot(*v)<1e-6:return None
    return math.degrees(math.acos(max(-1.,min(1.,sum(x*y for x,y in zip(u,v))/norm))))


def score_one(row,prediction):
    try:pred=pixels(valid_points(prediction))
    except ValueError:return dict(valid=False,semantic_valid=False)
    truth=row['points_px'];endpoints={}
    for name,index in [('start',0),('first_contact',1),('stop',-1)]:
        dx=pred[index][0]-truth[index][0];dy=pred[index][1]-truth[index][1]
        endpoints[name]=dict(dx=dx,dy=dy,distance_px=math.hypot(dx,dy))
    a=resample(truth[1:],33);b=resample(pred[1:],33)
    angles=[angle(a[i],a[i+1],b[i],b[i+1]) for i in range(32)]
    used=[x for x in angles if x is not None]
    return dict(valid=True,semantic_valid=valid_types(prediction),endpoints=endpoints,
        frechet_px=frechet(resample(truth),resample(pred)),
        direction=dict(approach_degrees=angle(truth[0],truth[1],pred[0],pred[1]),
                       post_contact_degrees=mean(used),post_contact_segments=len(used),
                       post_contact_segment_coverage=len(used)/32),
        event_order_correct=(valid_types(prediction) and prediction['point_types'][2:-1]==row['point_types'][2:-1])
            if row['event_supported'] else None)


def summarize(rows,predictions):
    n=len(rows);scores=[score_one(r,predictions.get(r['id'])) for r in rows]
    good=[s for s in scores if s['valid']];den=len(good)
    result=dict(total=n,valid=den,invalid_or_missing=n-den,coverage=den/n if n else None,
                semantic_valid=sum(s['semantic_valid'] for s in good),endpoints={})
    for name in ['start','first_contact','stop']:
        e=[s['endpoints'][name] for s in good]
        result['endpoints'][name]=dict(n=den,total=n,coverage=den/n if n else None,
            mae_xy_px=sum(abs(x['dx'])+abs(x['dy']) for x in e)/(2*den) if den else None,
            rmse_xy_px=math.sqrt(sum(x['dx']**2+x['dy']**2 for x in e)/(2*den)) if den else None,
            mean_distance_px=mean([x['distance_px'] for x in e]),
            mean_distance_diagonal_percent=mean([x['distance_px']/DIAGONAL*100 for x in e]),
            pass_rates={str(t):sum(x['distance_px']<=t for x in e)/n if n else None for t in THRESHOLDS})
    f=sorted(s['frechet_px'] for s in good)
    result['frechet']=dict(n=den,total=n,coverage=den/n if n else None,mean_px=mean(f),
        median_px=(f[(den-1)//2]+f[den//2])/2 if den else None,
        mean_diagonal_percent=mean([v/DIAGONAL*100 for v in f]))
    result['direction']={}
    for k in ['approach_degrees','post_contact_degrees']:
        values=[s['direction'][k] for s in good if s['direction'][k] is not None]
        result['direction'][k]=dict(mean=mean(values),n=len(values),total=n,coverage=len(values)/n if n else None)
    segments=sum(s['direction']['post_contact_segments'] for s in good)
    result['direction']['post_contact_segment_coverage']=segments/(n*32) if n else None
    eligible=[s for r,s in zip(rows,scores) if r['event_supported']]
    correct=sum(s.get('event_order_correct') is True for s in eligible)
    result['event_order']=dict(eligible=len(eligible),total=n,eligible_fraction=len(eligible)/n if n else None,
        correct=correct,accuracy=correct/len(eligible) if eligible else None,
        explicit_secondary_ball_contact_samples=sum('ball_contact' in r['point_types'][2:-1] for r in rows if r['event_supported']))
    return result


def report(rows,predictions):
    return dict(overall=summarize(rows,predictions),
        by_route_type={g:summarize([r for r in rows if r['route_type']==g],predictions)
                       for g in sorted({r['route_type'] for r in rows})},
        source_supported=summarize([r for r in rows if r['event_supported']],predictions),
        source_flagged=summarize([r for r in rows if not r['event_supported']],predictions))
