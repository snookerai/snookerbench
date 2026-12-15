"""Conservative, cloth-aligned ball-layout evidence, not a rack probability."""
import cv2
import numpy as np


def inspect_layout(path,reference=None):
    image=cv2.imread(str(path))
    if image is None:raise ValueError('missing layout image: '+str(path))
    image=cv2.resize(image,(640,360))
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    cloth=cv2.inRange(hsv,(35,65,35),(90,255,255));cloth[324:]=0
    contours,_=cv2.findContours(cloth,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:return dict(valid=False,reason='table_not_visible')
    hull=cv2.convexHull(max(contours,key=cv2.contourArea))
    if cv2.contourArea(hull)<640*360*.15:return dict(valid=False,reason='table_too_small')
    # Extreme hull corners also tolerate slight lens curvature along the rails.
    points=np.asarray(hull.reshape(-1,2),dtype=np.float32)
    total=points.sum(axis=1);difference=points[:,1]-points[:,0]
    quad=np.array([points[total.argmin()],points[difference.argmin()],points[total.argmax()],points[difference.argmax()]],dtype=np.float32)
    if len(np.unique(quad,axis=0))!=4:return dict(valid=False,reason='table_pose_uncertain')
    measured_quad=quad.copy()
    if reference is not None:
        if not reference['valid']:return dict(valid=False,reason='anchor_uncertain')
        if np.linalg.norm((quad-reference['_quad_abs'])/np.array([640,360]),axis=1).max()>.015:
            return dict(valid=False,reason='camera_or_table_pose_changed')
        # Fix registration to the first frame of this stationary run. Re-finding
        # corners in every compressed frame otherwise invents tiny ball motion.
        quad=reference['_quad_abs']
    transform=cv2.getPerspectiveTransform(quad,np.array([[0,0],[319,0],[319,639],[0,639]],dtype=np.float32))
    warped=cv2.warpPerspective(image,transform,(320,640))
    h=cv2.cvtColor(warped,cv2.COLOR_BGR2HSV)
    inner=np.zeros((640,320),np.uint8);inner[12:-12,12:-12]=255
    red=cv2.bitwise_or(cv2.inRange(h,(0,135,40),(12,255,255)),cv2.inRange(h,(165,135,40),(179,255,255)))
    white=cv2.inRange(h,(0,0,155),(179,130,255))
    # The pre-break cue ball can touch the far rail; do not clip it with the
    # inset used to suppress rail shadows. Pink-ball highlights are below baulk.
    cue_white=white.copy();cue_white[:, :8]=0;cue_white[:, -8:]=0
    black=cv2.inRange(h,(0,0,0),(179,255,65))
    colors=cv2.bitwise_or(red,cv2.inRange(h,(90,100,45),(145,255,255)))
    colors=cv2.bitwise_or(colors,cv2.inRange(h,(15,120,75),(34,255,255)))
    white=cv2.bitwise_and(white,inner);red=cv2.bitwise_and(red,inner)
    foreground=cv2.bitwise_and(cv2.bitwise_or(colors,cv2.bitwise_or(white,black)),inner)
    n,labels,stats,_=cv2.connectedComponentsWithStats(foreground)
    balls=np.zeros_like(foreground)
    for i in range(1,n):
        area=stats[i,cv2.CC_STAT_AREA]
        red_area=cv2.countNonZero(cv2.bitwise_and(red,np.uint8(labels==i)*255))
        x,y,w,height=stats[i,:4]
        rail=(x<=12 or x+w>=308) and w<22 or (y<=12 or y+height>=628) and height<40
        if rail:continue
        if area>700 and red_area<.65*area:return dict(valid=False,reason='player_cue_or_shadow_occludes_layout')
        if 8<=area<=10000:balls[labels==i]=255
    n,labels,stats,centers=cv2.connectedComponentsWithStats(cue_white)
    cue=np.zeros_like(white);count=0
    for i in range(1,n):
        if 20<=stats[i,cv2.CC_STAT_AREA]<=650 and centers[i,1]<=640*.32:cue[labels==i]=255;count+=1
    if not 1<=count<=3:return dict(valid=False,reason='cue_ball_not_unambiguously_visible')
    if cv2.countNonZero(red)<200:return dict(valid=False,reason='red_layout_not_visible')
    moments=cv2.moments(cue);cue_y=moments['m01']/max(1,moments['m00'])/640
    return dict(valid=True,balls=balls,red=red,white=cue,quad=quad/np.array([640,360],np.float32),_quad_abs=quad,
                red_pixels=cv2.countNonZero(red),white_components=count,cue_y=cue_y)


def mask_distance(first,second,tolerance=2):
    kernel=np.ones((2*tolerance+1,2*tolerance+1),np.uint8)
    missing_a=(first>0)&(cv2.dilate(second,kernel)==0)
    missing_b=(second>0)&(cv2.dilate(first,kernel)==0)
    total=np.count_nonzero(first)+np.count_nonzero(second)
    return float((np.count_nonzero(missing_a)+np.count_nonzero(missing_b))/max(1,total))


def same_layout(first,second):
    if not first['valid'] or not second['valid']:return dict(stable=False,reason='layout_observation_uncertain')
    pose=float(np.linalg.norm(first['quad']-second['quad'],axis=1).max())
    balls=mask_distance(first['balls'],second['balls']);red=mask_distance(first['red'],second['red']);white=mask_distance(first['white'],second['white'])
    return dict(stable=pose<=.01 and balls<=.018 and red<=.02 and white<=.07,
                pose_change=pose,ball_change=balls,red_change=red,white_change=white)


def fresh_rack_distance(layout,references):
    if not layout['valid']:return 1.
    if layout['white_components']!=1 or layout['cue_y']>.32:return 1.
    distances=[mask_distance(layout['red'],ref['red'],tolerance=4) for ref in references if ref['valid']]
    return min(distances,default=1.)
