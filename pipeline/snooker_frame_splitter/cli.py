#!/usr/bin/env python3
"""Input a video, directory, or JSON path list; export source-time per-game clips."""
import argparse
import json
from pathlib import Path
from pipeline import input_sources,run_batch

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',nargs='+');p.add_argument('--output',type=Path,required=True)
    p.add_argument('--resume',action='store_true');p.add_argument('--profile',default='auto')
    p.add_argument('--tesseract',default='tesseract');p.add_argument('--workers',type=int,default=8)
    p.add_argument('--width',type=int,default=1280);p.add_argument('--preroll',type=float,default=5)
    p.add_argument('--reserve-gib',type=float,default=20)
    p.add_argument('--encoder',choices=['copy','h264_nvenc','libx264'],default='copy')
    p.add_argument('--copy-fallback',choices=['h264_nvenc','libx264','error'],default='h264_nvenc')
    p.add_argument('--cpu-decode',action='store_true',help='disable CUDA decoding for NVENC exports')
    args=p.parse_args()
    if not 1<=args.workers<=32 or args.width<640 or args.preroll<0 or args.reserve_gib<2:p.error('invalid workers/width/preroll/reserve')
    options=vars(args).copy();options.pop('inputs');options.pop('output')
    result=run_batch(input_sources(args.inputs,args.output),args.output,options)
    print(json.dumps(result,ensure_ascii=False,indent=2));return 0 if result['status']=='complete' else 1

if __name__=='__main__':raise SystemExit(main())
