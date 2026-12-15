"""Small CPU digit crops; no model service, no shared environment changes."""
import csv
from datetime import datetime,timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import threading

import numpy as np
import cv2
from PIL import Image,ImageOps,ImageFilter

PROFILES=json.loads(Path(__file__).with_name('profiles.json').read_text())


def pixel_rect(rect,size):
    w,h=size
    return (max(0,round(rect[0]*w)),max(0,round(rect[1]*h)),min(w,round(rect[2]*w)),min(h,round(rect[3]*h)))


def parse_counter(text,best_of=None):
    text=''.join(text.split())
    m=re.fullmatch(r'(\d{1,2})\((\d{1,2})\)(\d{1,2})',text)
    if not m:
        if best_of is None:return None
        candidates=set()
        for opening in ('(', '', '1'):
            for closing in (')',''):
                if opening!='(' and closing!=')':continue
                match=re.fullmatch(r'(\d{1,2})'+re.escape(opening)+str(best_of)+re.escape(closing)+r'(\d{1,2})',text)
                if match:
                    pair=parse_counter(f'{match[1]}({best_of}){match[2]}')
                    if pair:candidates.add(pair)
        return next(iter(candidates)) if len(candidates)==1 else None
    if any(len(x)>1 and x.startswith('0') for x in (m[1],m[3])):return None
    left,best,right=map(int,m.groups());target=best//2+1
    if best_of is not None and best!=best_of:return None
    if best<3 or best%2!=1 or left>target or right>target or (left>=target and right>=target):return None
    return left,right,best


def infer_best_of(text):
    text=''.join(text.split())
    # At least one bracket glyph must anchor the format; never guess from digits alone.
    if '(' not in text and ')' not in text:return None
    choices=[best for best in range(3,76,2) if parse_counter(text,best) is not None]
    return choices[0] if len(choices)==1 else None


def profile_affinity(path,profile):
    if profile['name'] not in ('wst_red','wst_yellow'):return None
    image=cv2.imread(str(path))
    if image is None:raise ValueError('unreadable calibration image')
    x0,y0,x1,y1=pixel_rect(profile['counter'],(image.shape[1],image.shape[0]));hsv=cv2.cvtColor(image[y0:y1,x0:x1],cv2.COLOR_BGR2HSV)
    saturated=(hsv[:,:,1]>80)&(hsv[:,:,2]>50)
    if not saturated.any():return 0.
    hue=hsv[:,:,0];match=((hue<15)|(hue>165)) if profile['name']=='wst_red' else ((hue>=30)&(hue<=105))
    return float((match&saturated).sum()/saturated.sum())


class DigitOCR:
    def __init__(self,executable='tesseract',best_of=None,diagnostics_dir=None):
        self.executable=executable;self.best_of=best_of;self.cache={};self.lock=threading.Lock();self.calls=0
        self.diagnostics_dir=Path(diagnostics_dir) if diagnostics_dir is not None else None
        self.recoveries=[];self.context=threading.local()

    def recover_fpe(self,image,original,characters,psm):
        """One deterministic layout recovery for a reproduced Tesseract SIGFPE."""
        border=ImageOps.expand(image,border=20,fill=255);buf=io.BytesIO();border.save(buf,format='PNG');prepared=buf.getvalue()
        sha=hashlib.sha256(original).hexdigest();event=dict(time=datetime.now(timezone.utc).isoformat(),original_exit=-8,strategy='white_border_20_same_psm',psm=psm,characters=characters,original_sha256=sha,context=getattr(self.context,'value',{}))
        try:
            result=subprocess.run([self.executable,'stdin','stdout','--psm',str(psm),'-c','tessedit_char_whitelist='+characters,'tsv'],input=prepared,capture_output=True,timeout=15,env=dict(os.environ,OMP_THREAD_LIMIT='1'))
            event.update(fallback_exit=result.returncode,stdout=result.stdout.decode(errors='replace')[-2000:],stderr=result.stderr.decode(errors='replace')[-500:])
        except subprocess.TimeoutExpired:
            event['fallback_exit']='timeout';raise RuntimeError('local OCR failed: bordered recovery timeout; original exit=-8')
        finally:
            with self.lock:
                self.recoveries.append(event)
                if self.diagnostics_dir is not None:
                    self.diagnostics_dir.mkdir(parents=True,exist_ok=True)
                    (self.diagnostics_dir/(sha+'.original.png')).write_bytes(original)
                    (self.diagnostics_dir/(sha+'.bordered.png')).write_bytes(prepared)
                    with (self.diagnostics_dir/'recoveries.jsonl').open('a') as log:log.write(json.dumps(event,ensure_ascii=False)+'\n')
        return result

    def text(self,image,characters='0123456789',binary=True,padded=False,psm=7):
        image=ImageOps.grayscale(image)
        if image.height<120:image=image.resize((max(20,round(image.width*120/image.height)),120))
        if binary:image=image.point(lambda x:255 if x>170 else 0)
        if padded:
            # A tight single zero is otherwise often discarded by Tesseract.
            bg=int(np.median(np.asarray(image)[[0,-1],:]))
            if bg<128:image=ImageOps.invert(image)
            if binary:
                a=np.asarray(image);n,_,stats,_=cv2.connectedComponentsWithStats((a<128).astype('uint8'),8)
                boxes=[(x,y,w,h) for x,y,w,h,area in stats[1:] if area>=12 and h>=a.shape[0]*.25
                       and x>0 and y>0 and x+w<a.shape[1] and y+h<a.shape[0]]
                if boxes:
                    x0=min(b[0] for b in boxes);y0=min(b[1] for b in boxes)
                    x1=max(b[0]+b[2] for b in boxes);y1=max(b[1]+b[3] for b in boxes)
                    image=image.crop((x0,y0,x1,y1));image=image.resize((max(8,round(image.width*60/image.height)),60))
            image=ImageOps.expand(image,border=20,fill=255)
        key=hashlib.sha256(image.tobytes()+str(image.size).encode()+characters.encode()+str(psm).encode()).hexdigest()
        with self.lock:
            if key in self.cache:return self.cache[key]
        buf=io.BytesIO();image.save(buf,format='PNG')
        for attempt in range(2):
            try:
                p=subprocess.run([self.executable,'stdin','stdout','--psm',str(psm),'-c','tessedit_char_whitelist='+characters,'tsv'],
                    input=buf.getvalue(),capture_output=True,timeout=15,env=dict(os.environ,OMP_THREAD_LIMIT='1'))
            except subprocess.TimeoutExpired:
                if attempt==0:continue
                raise RuntimeError('local OCR failed: timeout after two local attempts')
            if not p.returncode:break
        if p.returncode==-8:p=self.recover_fpe(image,buf.getvalue(),characters,psm)
        if p.returncode:raise RuntimeError(f'local OCR failed: exit={p.returncode}; '+p.stderr.decode(errors='replace')[-500:])
        words=[];scores=[]
        for row in csv.DictReader(io.StringIO(p.stdout.decode()),delimiter='\t'):
            if row.get('text','').strip():words.append(row['text'].strip());scores.append(float(row['conf']))
        result=(''.join(words),sum(scores)/len(scores) if scores else 0.)
        with self.lock:self.cache[key]=result;self.calls+=1
        return result

    def read(self,path,seconds,profile,points=True):
        self.context.value=dict(source_image=str(path),seconds=seconds,profile=profile['name'])
        with Image.open(path) as opened:image=opened.convert('RGB')
        crop=image.crop(pixel_rect(profile['counter'],image.size))
        text,confidence=self.text(crop,'0123456789()',binary=False)
        best=self.best_of or infer_best_of(text);parsed=parse_counter(text,best)
        if parsed is None:
            text2,c2=self.text(crop,'0123456789()',binary=True)
            best2=self.best_of or infer_best_of(text2) or best;parsed2=parse_counter(text2,best2)
            if parsed2:text,confidence,parsed,best=text2,c2,parsed2,best2
            elif best is None:best=best2
        if parsed:left,right,best=parsed
        else:
            w,h=crop.size;values=[];conf=[]
            for rect in ([.02,.05,.34,.95],[.70,.05,.95,.95]):
                digit=crop.crop(pixel_rect(rect,(w,h)))
                choices=[self.text(digit,binary=False),self.text(digit,binary=True,padded=True,psm=13)]
                limit=best//2+1 if best else 50
                choices=[(t,c) for t,c in choices if re.fullmatch(r'\d{1,2}',t) and int(t)<=limit]
                t,c=max(choices,key=lambda v:v[1]) if choices else ('',0.)
                values.append(int(t) if re.fullmatch(r'\d{1,2}',t) else None);conf.append(c)
            left,right=values;confidence=min(conf)
        target=best//2+1 if best else 50
        if left is None or right is None or max(left,right)>target or (best and min(left,right)>=target):left=right=None
        values={}
        for key in ('points_left','points_right'):
            if points and left is not None:
                panel=image.crop(pixel_rect(profile[key],image.size))
                panel=panel.crop(pixel_rect([.15,.12,.85,.88],panel.size))
                t,_=self.text(panel,binary=True,padded=True)
                if not re.fullmatch(r'\d{1,3}',t):t,_=self.text(panel,binary=True,padded=True,psm=13)
                if not re.fullmatch(r'\d{1,3}',t):t,_=self.text(panel,binary=False,padded=True)
                values[key]=int(t) if re.fullmatch(r'\d{1,3}',t) and (int(t)!=0 or t=='0') else None
            else:values[key]=None
        return dict(seconds=seconds,left=left,right=right,best_of=best,confidence=round(confidence,2),
            raw_counter=text,profile=profile['name'],image=str(path),**values)
