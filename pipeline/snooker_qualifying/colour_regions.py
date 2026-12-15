"""Local OpenCV ball-colour proposals; no model-service dependency.

Adapted from the existing source contour supplement.
"""
import cv2
import numpy as np

def colour_regions(image, colour, chroma_only=False):
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    hue,sat,val=cv2.split(hsv)
    green=((hue>32)&(hue<95)&(sat>60)&(val>40)).astype(np.uint8)
    contours=cv2.findContours(green,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:return []
    cloth=max(contours,key=cv2.contourArea)
    if cv2.contourArea(cloth)<image.shape[0]*image.shape[1]*.08:return []
    inside=np.zeros_like(green)
    cv2.fillConvexPoly(inside,cv2.convexHull(cloth),1)
    inside=cv2.erode(inside,np.ones((7,7),np.uint8))
    # A red ball's lower hemisphere often becomes dark orange/brown. Selecting
    # only vivid red shifts its centre upwards; include the dark non-green rim.
    blue,green_channel,red=cv2.split(image.astype(np.float32))
    if colour=='red':mask=((red>green_channel*1.10)&(red>blue*1.25)&(sat>90)&(val>22)&(inside>0))
    elif colour=='black':mask=(val<70)&(inside>0)
    else:return []
    if colour=='red' and chroma_only:
        mask=(((hue<13)|(hue>168))&(sat>105)&(val>45)&(inside>0))
    mask=cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    result=[]
    for c in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]:
        area=cv2.contourArea(c)
        if len(c)<8 or not 32<area<6000:continue
        (x,y),axes,angle=cv2.fitEllipse(c)
        small,big=sorted(axes)
        if not 7<small<65 or big>105 or big/small>3.4:continue
        coverage=area/max(1.,np.pi*small*big/4)
        if not .58<coverage<1.22:continue
        result.append(dict(colour=colour,pixel=[float(x),float(y)],
            box=[x-big/2,y-big/2,x+big/2,y+big/2],radiusPx=float(small/2),confidence=.45,
            proposalMethod='native_red_chroma_region' if chroma_only else 'native_colour_silhouette',identityRequiresTemporalCheck=True,
            sourceMeasurement=True,silhouetteCoverage=float(coverage),ellipseAxesPx=list(axes)))
    return result


