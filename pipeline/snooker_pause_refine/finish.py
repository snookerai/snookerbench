"""One batch's final verification stage. No recurring scheduler or model calls."""
import argparse
from collections import Counter
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import sqlite3
import time
from verify_run import verify


def publish(run,states,result=None):
    """Write final_report.json: progress while jobs run, then the verification outcome."""
    count=Counter(states.values());failed={j:s for j,s in states.items() if 'failed' in s}
    report=dict(total=len(states),complete=count['complete'],failed=len(failed),failed_jobs=failed,
                state='running' if result is None else ('verified' if result.get('status')=='verified' else 'needs_attention'),
                updated_at=datetime.now(timezone.utc).isoformat())
    if result is not None:report['verification']=result
    p=run/'final_report.json';temp=p.with_suffix('.tmp.json');temp.write_text(json.dumps(report,ensure_ascii=False,indent=2));temp.replace(p)


def finish(run,web):
    run=Path(run)
    while True:
        with sqlite3.connect((run/'queue.sqlite').as_uri()+'?mode=ro',uri=True) as c:states=dict(c.execute('SELECT id,status FROM jobs'))
        if all(s=='complete' or 'failed' in s for s in states.values()):break
        publish(run,states);time.sleep(30)
    try:
        verify(run,web=web)
        result=json.loads((run/'verification.json').read_text())
    except Exception as e:
        result=dict(status='failed',verification_exception=repr(e))
    cfg=json.loads((run/'config.json').read_text());size=0
    for path in run.rglob('*'):
        try:
            if path.is_file():size+=path.stat().st_size
        except FileNotFoundError:pass  # Atomic report/SQLite temporary files can vanish.
    result.update(run_bytes=size,free_bytes=shutil.disk_usage(run).free,
                  elapsed_seconds=(datetime.now(timezone.utc)-datetime.fromisoformat(cfg['created_at'])).total_seconds(),
                  finished_at=datetime.now(timezone.utc).isoformat())
    (run/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));publish(run,states,result)
    print('REFINEMENT_COMPLETE' if result['status']=='verified' else 'REFINEMENT_NEEDS_ATTENTION',flush=True)
    return result['status']=='verified'


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--web');a=p.parse_args()
    raise SystemExit(0 if finish(a.run,a.web) else 1)
