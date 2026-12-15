"""Cheap continuous cloth-geometry check after DINO chooses the main view."""
import cv2
import numpy as np


def cloth_mask(image,size=(320,180)):
    small=cv2.resize(image,size);hsv=cv2.cvtColor(small,cv2.COLOR_BGR2HSV)
    mask=cv2.inRange(hsv,(32,60,35),(95,255,255))
    contours=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:return np.zeros(mask.shape,np.uint8)
    largest=max(contours,key=cv2.contourArea)
    component=np.zeros_like(mask);cv2.drawContours(component,[largest],-1,255,-1)
    return component


def view_score(image,quad):
    cloth=cloth_mask(image);reference=np.zeros_like(cloth)
    q=np.array(quad)*[cloth.shape[1]/image.shape[1],cloth.shape[0]/image.shape[0]]
    cv2.fillConvexPoly(reference,np.round(q).astype(np.int32),255)
    a=cloth>0;b=reference>0
    return float(np.count_nonzero(a&b)/max(1,np.count_nonzero(a|b)))


def estimate_quad(image):
    mask=cloth_mask(image,(960,540));contours=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:return None
    hull=cv2.convexHull(max(contours,key=cv2.contourArea));perimeter=cv2.arcLength(hull,True)
    for epsilon in [.01,.015,.02,.025,.03,.04]:
        q=cv2.approxPolyDP(hull,epsilon*perimeter,True).reshape(-1,2)
        if len(q)!=4:continue
        q=q.astype(float)*[image.shape[1]/960,image.shape[0]/540]
        top=q[np.argsort(q[:,1])[:2]];bottom=q[np.argsort(q[:,1])[2:]]
        top=top[np.argsort(top[:,0])];bottom=bottom[np.argsort(bottom[:,0])]
        ordered=np.array([top[0],top[1],bottom[1],bottom[0]])
        if cv2.contourArea(ordered.astype(np.float32))<image.shape[0]*image.shape[1]*.20:continue
        return ordered.tolist()
    return None
