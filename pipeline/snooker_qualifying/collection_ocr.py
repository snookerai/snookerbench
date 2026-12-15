"""OCR interpreter entry point; deliberately does not import the video runtime."""
import argparse,json,sys
from pathlib import Path
import scan_scores

def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--models',required=True)
    a=p.parse_args();b=a.base.resolve();cfg=json.loads((b/'config.json').read_text())
    sys.argv=[__file__,'--source-run',str(b/'source_scan'),'--out',str(b/'ocr'),'--models',a.models,'--frame',str(cfg['frame'])]
    scan_scores.main()

if __name__=='__main__':main()
