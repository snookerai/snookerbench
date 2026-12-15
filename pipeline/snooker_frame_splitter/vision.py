"""Cheap rack-layout evidence, explicitly a heuristic rather than probability."""
import cv2
import numpy as np


def rack_evidence(path):
    image=cv2.imread(str(path))
    if image is None:raise ValueError('unreadable evidence image')
    image=cv2.resize(image,(640,360));hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    cloth=cv2.inRange(hsv,(35,65,35),(90,255,255));cloth[324:]=0
    contours,_=cv2.findContours(cloth,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:return dict(rack_score=0.,table_visible=False)
    c=max(contours,key=cv2.contourArea)
    if cv2.contourArea(c)<640*360*.12:return dict(rack_score=0.,table_visible=False)
    hull=cv2.convexHull(c);x,y,w,h=cv2.boundingRect(hull);table=np.zeros((360,640),np.uint8);cv2.fillConvexPoly(table,hull,255)
    table=cv2.erode(table,np.ones((7,7),np.uint8))
    red=cv2.bitwise_or(cv2.inRange(hsv,(0,140,40),(10,255,255)),cv2.inRange(hsv,(170,140,40),(179,255,255)))
    red=cv2.bitwise_and(red,table);merged=cv2.morphologyEx(red,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,_,stats,_=cv2.connectedComponentsWithStats(merged)
    if n<2:return dict(rack_score=0.,table_visible=True)
    bx,by,bw,bh,area=stats[1:][np.argmax(stats[1:,cv2.CC_STAT_AREA])]
    share=min(1.,int(area)/max(1,cv2.countNonZero(red)));cx=(bx+bw/2-x)/w;cy=(by+bh/2-y)/h
    candidate=bool(share>.75 and .045<bw/w<.25 and .035<bh/h<.25 and .35<cx<.65 and .48<cy<.88 and area>60)
    blue=cv2.bitwise_and(cv2.inRange(hsv,(90,100,40),(135,255,255)),table)
    blue_center=blue[y+int(.25*h):y+int(.68*h),x+int(.35*w):x+int(.65*w)]
    score=.85 if candidate and cv2.countNonZero(blue_center)>3 else .65 if candidate else 0.
    return dict(rack_score=score,table_visible=True,red_cluster_share=float(share),
                warning='compact red clusters can persist during play; require score/temporal evidence')
