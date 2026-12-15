"""Conservative pause proposals: frame ordinal is a prior, never the sole evidence."""
import bisect,copy
from collections import Counter

def _runs(rows,flag,min_seconds,max_gap):
    groups=[];group=[]
    for row in sorted(rows,key=lambda r:r['seconds']):
        if not flag(row):continue
        if group and row['seconds']-group[-1]['seconds']>max_gap:
            groups.append(group);group=[]
        group.append(row)
    if group:groups.append(group)
    return [g for g in groups if len(g)>=3 and g[-1]['seconds']-g[0]['seconds']>=min_seconds]

def candidates(rows,frames,min_seconds=180,max_gap=20):
    if not frames:return []
    starts=[f.get('actual_start_seconds',f['start_seconds']) for f in frames];found=[]
    flags={'no_table':lambda r:r.get('table_visible') is False,
           'score_missing':lambda r:r.get('left') is None or r.get('right') is None,
           'zero_rack':lambda r:r.get('points_left')==0 and r.get('points_right')==0 and (r.get('rack_score') or 0)>=.7}
    for kind,flag in flags.items():
        for group in _runs(rows,flag,min_seconds,max_gap):
            a,b=group[0]['seconds'],group[-1]['seconds']
            if a<60:continue
            index=max(0,bisect.bisect_right(starts,a)-1);frame=frames[index];end=frame.get('actual_end_seconds',frame['end_seconds'])
            if b>=end or b-a>2400:continue
            duplicate=next((c for c in found if c['segment_index']==index+1 and max(0,min(b,c['end_seconds'])-max(a,c['start_seconds']))>=.7*min(b-a,c['end_seconds']-c['start_seconds'])),None)
            if duplicate:duplicate['signals'].append(kind);continue
            location='tail' if a-starts[index]>=90 and end-b<=300 and index+1<len(frames) else 'prefix_or_internal'
            found.append(dict(kind=kind,signals=[kind],start_seconds=a,end_seconds=b,duration_seconds=b-a,observations=len(group),segment_index=index+1,expected_position=index+1 in (4,5),location=location))
    return sorted(found,key=lambda c:c['start_seconds'])

def score_bracket(rows,candidate,frames):
    def stable(near):
        values=[(r['left'],r['right']) for r in near if type(r.get('left')) is int and type(r.get('right')) is int]
        if not values:return None
        pair,n=Counter(values).most_common(1)[0]
        return pair if n>=3 and n/len(values)>=.7 else None
    a,b=candidate['start_seconds'],candidate['end_seconds'];i=candidate['segment_index']-1
    before=stable([r for r in rows if a-90<=r['seconds']<a]);after=stable([r for r in rows if b<r['seconds']<=b+90])
    valid=bool(before and after and i+1<len(frames) and list(before)==frames[i].get('frame_score') and list(after)==frames[i+1].get('frame_score') and (after[0]-before[0],after[1]-before[1]) in ((1,0),(0,1)))
    return dict(valid=valid,before=before,after=after)

def adjust_frames(frames,segment_index,previous_end,resume_start):
    i=segment_index-1
    if i<0 or i+1>=len(frames):raise ValueError('pause needs two adjacent games')
    result=copy.deepcopy(frames);left,right=result[i:i+2];a=left.get('actual_start_seconds',left['start_seconds']);old=right.get('actual_start_seconds',right['start_seconds']);end=right.get('actual_end_seconds',right['end_seconds'])
    if not a+60<previous_end<resume_start<=old<end:raise ValueError('unsafe/overlapping adjusted interval')
    left.update(end_seconds=previous_end,actual_end_seconds=previous_end)
    right.update(start_seconds=resume_start,actual_start_seconds=resume_start)
    right.pop('copy_seek_seconds',None)
    return result


def visual(path):
    import cv2,numpy as np
    image=cv2.imread(str(path))
    if image is None:raise ValueError('missing cached image')
    image=cv2.resize(image,(320,180))[:150];hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    green=cv2.inRange(hsv,(35,65,35),(90,255,255));contours,_=cv2.findContours(green,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    area=max((cv2.contourArea(c) for c in contours),default=0)/green.size
    blue=np.count_nonzero(cv2.inRange(hsv,(90,80,40),(145,255,255)))/green.size;dark=float((cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)<80).mean())
    # A central Match Stats card hides the arena in whole-image fractions.
    # Require its broad gold header and white body, then inspect the exposed
    # background strips. A card alone or a live green table is not evidence.
    stats=False;panel=None;height,width=green.shape
    gold=cv2.inRange(hsv,(15,80,100),(40,255,255))
    headers,_=cv2.findContours(gold,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    for contour in headers:
        x,y,w,h=cv2.boundingRect(contour)
        if not (.4*width<=w<=.85*width and .06*height<=h<=.22*height and y<=.2*height and cv2.contourArea(contour)>=.6*w*h):continue
        body=hsv[y+h:,x:x+w]
        if not body.size:continue
        white=float(((body[:,:,1]<85)&(body[:,:,2]>150)).mean())
        outside=np.ones(green.shape,dtype=bool);outside[:,x:x+w]=False
        if outside.mean()<.2:continue
        exposed=hsv[outside];outer_blue=float(((exposed[:,0]>=90)&(exposed[:,0]<=145)&(exposed[:,1]>=80)&(exposed[:,2]>=40)).mean())
        outer_dark=float((cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)[outside]<80).mean())
        if area<.04 and white>=.55 and outer_blue>.04 and outer_dark>.65:
            stats=True;panel=dict(box=[x,y,w,h],white_fraction=round(white,5),outside_blue_fraction=round(outer_blue,5),outside_dark_fraction=round(outer_dark,5));break
    # The ordinary arena view contains a small, distant green table. Darkness
    # and blue clothing/crowds alone do not establish that camera view.
    return dict(green_area=round(area,5),blue_fraction=round(float(blue),5),dark_fraction=round(dark,5),statistics_overlay=stats,statistics_panel=panel,arena_pause=bool(.001<=area<.04 and blue>.04 and dark>.55 or stats))


def verify(candidate,rows,frames,feature=visual):
    result=dict(candidate,score_evidence=score_bracket(rows,candidate,frames));reasons=[];samples=[]
    # Missing score/rack/no-table are proposal signals, not a visual verdict.
    # Every proposal must satisfy the same arena, score and boundary checks.
    # Local fourth/fifth game is a useful prior, not a veto on otherwise
    # confirmed arena pauses (session starts and shorter between-game breaks vary).
    if candidate['location']!='tail':reasons.append('prefix_or_internal_pause_needs_review')
    if not result['score_evidence']['valid']:reasons.append('score_increment_not_confirmed')
    a,b=candidate['start_seconds'],candidate['end_seconds'];cache={}
    def features(row):
        if row['image'] not in cache:cache[row['image']]=feature(row['image'])
        return cache[row['image']]
    for fraction in (.1,.3,.5,.7,.9):
        row=min(rows,key=lambda r:abs(r['seconds']-(a+(b-a)*fraction)));samples.append(dict(seconds=row['seconds'],image=row['image'],**features(row)))
    # These five images are diagnostic context. The dense continuous core
    # below, rather than a vote over the rough proposal, authorizes removal.
    if len({r['seconds'] for r in samples})<5:reasons.append('arena_visual_evidence_insufficient')
    result['visual_samples']=samples
    if not reasons:
        # Proposal onset may be only OCR loss, and five sparse images do not
        # prove continuous absence of play. Trim only an observed arena core.
        groups=[];group=[]
        for row in sorted((r for r in rows if a<=r['seconds']<=b),key=lambda r:r['seconds']):
            if not features(row)['arena_pause']:
                if group:groups.append(group);group=[]
                continue
            if group and row['seconds']-group[-1]['seconds']>20:groups.append(group);group=[]
            group.append(row)
        if group:groups.append(group)
        # The proposal still spans >=180s; transitions/nearby play can occupy
        # its edges. Remove only a continuously observed >=60s arena core.
        cores=[g for g in groups if len(g)>=3 and g[-1]['seconds']-g[0]['seconds']>=60]
        if not cores:reasons.append('continuous_arena_pause_not_confirmed')
        else:
            core=max(cores,key=lambda g:(g[-1]['seconds']-g[0]['seconds'],-g[0]['seconds']))
            a,b=core[0]['seconds'],core[-1]['seconds']
            result.update(arena_core_start_seconds=a,arena_core_end_seconds=b,arena_core_observations=len(core))
    if not reasons:
        i=candidate['segment_index'];old_start=frames[i].get('actual_start_seconds',frames[i]['start_seconds'])
        # Preserve the first return after this core. A later crowd/player
        # closeup can resemble the arena and must not move the cut past play.
        returns=sorted((r for r in rows if b<r['seconds']<=old_start+15 and not features(r)['arena_pause']),key=lambda r:r['seconds'])
        if len(returns)<2:reasons.append('return_to_game_not_confirmed')
        else:
            target=min(old_start,b,returns[0]['seconds']-20)
            preceding=[r['seconds'] for r in rows if r['seconds']<=target]
            resume=max(preceding) if preceding else target;previous_end=a+5
            try:adjust_frames(frames,candidate['segment_index'],previous_end,resume)
            except ValueError:reasons.append('unsafe_adjusted_boundaries')
            else:result.update(previous_game_end_seconds=previous_end,next_game_start_seconds=resume,removed_seconds=resume-previous_end,postroll_seconds=5,resume_preroll_seconds=20)
    result.update(auto_eligible=not reasons,review_reasons=reasons)
    return result
