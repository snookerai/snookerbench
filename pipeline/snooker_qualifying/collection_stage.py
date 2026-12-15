"""Run one existing pipeline stage for each prepared visit of a segmented clip."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
from batch_run import stages,archive_partial,save,SCRIPTS


def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--stage',required=True);p.add_argument('--batch-size',type=int,default=4)
    a=p.parse_args();b=a.base.resolve();prepared=json.loads((b/'prepared_visits.json').read_text())
    stage=next(s for s in stages(a.batch_size) if s['name']==a.stage);results=[]
    for visit in prepared['visits']:
        base=Path(visit['path']);statepath=base/'visit_stages.json'
        state=json.loads(statepath.read_text()) if statepath.exists() else {}
        old=state.get(a.stage,{})
        if old.get('status')=='completed' and all((base/x).is_file() for x in stage['outputs']):
            results.append(dict(id=visit['id'],status='reused'));continue
        attempt=old.get('attempt',0)+1;archive_partial(base,stage,attempt);(base/'logs').mkdir(exist_ok=True)
        logpath=base/'logs'/f'{a.stage}.{attempt}.log';started=time.time()
        command=[sys.executable,str(SCRIPTS/'offline_run.py'),str(SCRIPTS/stage['script']),*stage['args']]
        with logpath.open('w') as log:
            child=subprocess.Popen(command,cwd=base,stdout=log,stderr=subprocess.STDOUT)
            state[a.stage]=dict(status='running',pid=child.pid,started_at=started,attempt=attempt,log=str(logpath));save(statepath,state)
            rc=child.wait()
        missing=[x for x in stage['outputs'] if not (base/x).is_file()]
        state[a.stage].update(status='completed' if rc==0 and not missing else 'failed',exit_code=rc,missing=missing,elapsed_s=time.time()-started)
        save(statepath,state);results.append(dict(id=visit['id'],**state[a.stage]))
        print(json.dumps(dict(visit=visit['id'],stage=a.stage,status=state[a.stage]['status'])),flush=True)
    failures=[x for x in results if x['status']=='failed']
    out=b/'stages';out.mkdir(exist_ok=True);save(out/(a.stage+'.json'),dict(results=results,failed=len(failures)))
    if failures:raise SystemExit(1)


if __name__=='__main__':main()
