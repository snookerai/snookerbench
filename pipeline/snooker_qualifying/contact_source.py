"""Extract auditable source silhouette proposals from bounded contact crops.

These colour masks are candidate generators. Temporal/geometry validation in
contact_recovery is mandatory; never use the raw list as labelled ball tracks.
"""
import argparse,json
from pathlib import Path
import cv2
import numpy as np


def proposals(image,box):
    h,s,v=cv2.split(cv2.cvtColor(image,cv2.COLOR_BGR2HSV));balls=[]
    masks={
        'cue_ball':(h>=14)&(h<=38)&(s<175)&(v>180),
        'pink':((h<15)|(h>160))&(s>60)&(s<195)&(v>180),
        'brown':(h>=5)&(h<=24)&(s>140)&(v>65)&(v<240),
        'blue':(h>90)&(h<125)&(s>150)&(v>80),
        'green':(h>70)&(h<94)&(s>140)&(v>55),
        'yellow':(h>=20)&(h<=38)&(s>170)&(v>140),
        # Fast objects mix with the green cloth; only elongated streaks may
        # use this wider hue range. They cannot refine static seed centres.
        'brown_streak':(h>=5)&(h<=40)&(s>80)&(v>65)&(v<240),
        'blue_streak':(h>75)&(h<125)&(s>80)&(v>60),
        'red':((h<14)|(h>165))&(s>155)&(v>70)}
    for colour,mask in masks.items():
        mask=cv2.morphologyEx(mask.astype('uint8')*255,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        for c in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]:
            if len(c)<7 or not 35<cv2.contourArea(c)<2800:continue
            xy,axes,angle=cv2.fitEllipse(c);a,b=sorted(axes)
            if not 2.5<a<38 or b>150 or b/a>25:continue
            coverage=cv2.contourArea(c)/(np.pi*a*b/4)
            if not .4<coverage<1.3:continue
            if colour.endswith('_streak') and b/a<2.2:continue
            balls.append(dict(colour=colour.replace('_streak',''),motion_only=colour.endswith('_streak'),
                pixel=[xy[0]+box[0],xy[1]+box[1]],axes=list(axes),ellipse_angle=angle,radius_px=a/2,
                confidence=.45,proposal_method='source_hsv_ellipse',source_measurement=True))
    return balls


def run(sources,output):
    cases={}
    for source in sources:
        for folder in sorted(source.iterdir()):
            if not folder.is_dir() or not (folder/'frames.json').exists():continue
            rows=[]
            for frame in json.loads((folder/'frames.json').read_text()):
                image=cv2.imread(str(folder/frame['file']))
                if image is None:raise ValueError(f'Missing source image: {folder/frame["file"]}')
                rows.append(dict(**frame,balls=proposals(image,frame['box'])))
            cases[folder.name]=dict(case=folder.name,rows=rows)
    output.write_text(json.dumps(list(cases.values()),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--sources',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.sources,a.output)
