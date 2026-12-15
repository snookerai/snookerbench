"""Per-video leave-one-out diagnostic; references from the held-out video are excluded from evaluation."""
import argparse,json,time
from collections import Counter
from pathlib import Path
import numpy as np
from embeddings import Encoder,references,scores,atomic,digest


def run(snapshot_path,model,output,device='cuda:0'):
    data=json.loads(Path(snapshot_path).read_text());output=Path(output);output.mkdir(parents=True,exist_ok=True)
    refs=references(data);atomic(output/'references.json',refs)
    encoder=Encoder(model,device);ref_values=encoder.encode(refs,output/'reference_embeddings.npz')
    print('REFERENCES',dict(Counter((r['cohort'],r['role']) for r in refs)),flush=True)
    jobs={j['id']:j for j in data['jobs']};metrics=[]
    for job_id in [r['job_id'] for r in data['reviews']]:
        job=jobs[job_id];cohort='qualifier' if 'qualif' in job['title'].lower() else 'main'
        rows=json.loads((Path(job['output_dir'])/'coarse_reads.json').read_text())[::3]
        values=encoder.encode(rows,output/(job_id+'.npz'));held=scores(values,ref_values,refs,exclude_job=job_id)[cohort]
        all_scores=scores(values,ref_values,refs)[cohort]
        records=[]
        for i,row in enumerate(rows):
            records.append(dict(seconds=row['seconds'],image=row['image'],positive=float(all_scores['positive'][i]),margin=float(all_scores['margin'][i]),
                                held_positive=float(held['positive'][i]) if held else None,held_margin=float(held['margin'][i]) if held else None))
        atomic(output/(job_id+'.scores.json'),records)
        for case in [c for c in data['cases'] if c['job_id']==job_id]:
            a,b=case['item']['start_seconds'],case['item']['end_seconds']
            indexes=[i for i,r in enumerate(rows) if a+30<=r['seconds']<=b-30]
            result=dict(job_id=job_id,item_id=case['item']['id'],decision=case['item']['decision'],n=len(indexes),
                        sampled_positive_q=np.quantile(held['positive'][indexes],[0,.1,.5,.9,1]).tolist() if held and indexes else None,
                        sampled_margin_q=np.quantile(held['margin'][indexes],[0,.1,.5,.9,1]).tolist() if held and indexes else None)
            metrics.append(result);print('METRIC',json.dumps(result),flush=True)
        atomic(output/'progress.json',dict(status='running',completed_videos=len(set(r['job_id'] for r in metrics))))
    atomic(output/'evaluation.json',dict(method='leave-one-source-video-out diagnostic; automatic live controls are not evaluation GT',
                                        snapshot_sha256=digest(snapshot_path),model=encoder.identity,metrics=metrics))
    atomic(output/'progress.json',dict(status='complete',completed_videos=len(data['reviews'])))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--snapshot',required=True);p.add_argument('--model',required=True);p.add_argument('--output',required=True);p.add_argument('--device',default='cuda:0');a=p.parse_args();run(a.snapshot,a.model,a.output,a.device)
