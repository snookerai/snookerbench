"""One command: inference, sequential-frame evidence, uncertainty review notes."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,required=True)
    p.add_argument('--tools',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--segments',nargs='+',required=True)
    p.add_argument('--annotation-state',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists(): raise FileExistsError('Choose a new output directory')
    here=Path(__file__).resolve().parent
    subprocess.run([sys.executable,'-u',str(here/'pilot.py'),*sys.argv[1:]],check=True)
    subprocess.run([sys.executable,str(here/'refine.py'),'--run',str(args.output)],check=True)
    subprocess.run([sys.executable,str(here/'assess.py'),'--run',str(args.output)],check=True)
    print('PIPELINE_COMPLETE '+str(args.output),flush=True)


if __name__=='__main__': main()
