"""Independent resume-safe supplement queue. Original queue/annotations stay intact."""
import argparse,fcntl,hashlib,json,os,shutil,sqlite3,sys,time,traceback
from datetime import datetime,timezone
from contextlib import contextmanager
from pathlib import Path
from embeddings import Encoder,atomic,digest
from analyze import analyze
from media_output import export
from policy import is_conservative,settings_for


def code_hash(folder):
    h=hashlib.sha256()
    for p in sorted(Path(folder).iterdir()):
        if p.suffix not in ('.py','.js') or p.name.startswith('test_'):continue
        h.update(p.name.encode());h.update(p.read_bytes())
    return h.hexdigest()


@contextmanager
def db(run):
    c=sqlite3.connect(Path(run)/'queue.sqlite',timeout=30);c.row_factory=sqlite3.Row
    try:yield c;c.commit()
    except BaseException:c.rollback();raise
    finally:c.close()


def prepare(root,snapshot,pilot,output,shards=2,policy='final_10min',only_jobs=None,reuse_roots=(),reference_snapshot=None):
    output=Path(output).resolve();root=Path(root).resolve()
    if output.exists():raise FileExistsError('new run directory required')
    output.mkdir(parents=True);code=output/'code';code.mkdir()
    for p in Path(__file__).parent.iterdir():
        if p.suffix in ('.py','.js') and not p.name.startswith('test_'):shutil.copy2(p,code/p.name)
    shutil.copy2(snapshot,output/'human_snapshot.json')
    shutil.copy2(Path(pilot)/'references.json',output/'references.json');shutil.copy2(Path(pilot)/'reference_embeddings.npz',output/'reference_embeddings.npz')
    snapshot_data=json.loads(Path(snapshot).read_text())
    selected=[j for j in snapshot_data['jobs'] if only_jobs is None or j['id'] in only_jobs]
    if not selected:raise ValueError('no selected jobs')
    cfg=dict(root=str(root),created_at=datetime.now(timezone.utc).isoformat(),snapshot_sha256=digest(output/'human_snapshot.json'),code_sha256=code_hash(code),shards=shards,policy=policy,reuse_roots=list(map(str,reuse_roots)),
             pilot=str(Path(pilot).resolve()),model=os.environ.get('DINOV3_MODEL',str(Path(__file__).resolve().parents[1]/'snooker_view_classifier/models/facebook--dinov3-vits16-pretrain-lvd1689m')),
             reference_sha256=digest(output/'reference_embeddings.npz'),reference_manifest_sha256=digest(output/'references.json'),min_free_bytes=100*1024**3)
    if is_conservative(policy):cfg['conservative_settings']=settings_for(policy)
    if reference_snapshot:
        shutil.copy2(reference_snapshot,output/'reference_snapshot.json')
        cfg['reference_snapshot_sha256']=digest(output/'reference_snapshot.json')
    atomic(output/'config.json',cfg)
    with db(output) as c:
        c.execute('PRAGMA journal_mode=WAL');c.execute('CREATE TABLE jobs(id TEXT PRIMARY KEY,position INTEGER,shard INTEGER,status TEXT,error TEXT,stats TEXT)')
        c.executemany('INSERT INTO jobs VALUES(?,?,?,?,?,?)',[(j['id'],i,i%shards,'analysis_pending',None,None) for i,j in enumerate(selected)])
    publish(output);print(str(output))


def load_run(run):
    run=Path(run).resolve();cfg=json.loads((run/'config.json').read_text())
    if code_hash(run/'code')!=cfg['code_sha256'] or digest(run/'human_snapshot.json')!=cfg['snapshot_sha256']:raise ValueError('frozen run changed')
    if digest(run/'reference_embeddings.npz')!=cfg['reference_sha256'] or digest(run/'references.json')!=cfg['reference_manifest_sha256']:raise ValueError('frozen references changed')
    if cfg.get('policy')=='final_10min' and cfg.get('conservative_settings')!=settings_for('final_10min'):raise ValueError('final safety policy changed')
    if cfg.get('reference_snapshot_sha256') and digest(run/'reference_snapshot.json')!=cfg['reference_snapshot_sha256']:raise ValueError('reference snapshot changed')
    data=json.loads((run/'human_snapshot.json').read_text())
    return run,cfg,data,{j['id']:j for j in data['jobs']}


def analysis_worker(run,shard,gpu):
    import numpy as np
    run,cfg,data,jobs=load_run(run)
    with (run/f'analysis-{shard}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with db(run) as c:c.execute("UPDATE jobs SET status='analysis_pending' WHERE shard=? AND status='analysis_running'",(shard,))
        encoder=Encoder(cfg['model'],device=f'cuda:{gpu}')
        refs=json.loads((run/'references.json').read_text());values=np.load(run/'reference_embeddings.npz',allow_pickle=False)['embeddings']
        while True:
            with db(run) as c:
                c.execute('BEGIN IMMEDIATE');row=c.execute("SELECT * FROM jobs WHERE shard=? AND status='analysis_pending' ORDER BY position LIMIT 1",(shard,)).fetchone()
                if row is None:break
                c.execute("UPDATE jobs SET status='analysis_running',error=NULL WHERE id=?",(row['id'],))
            job=jobs[row['id']];directory=run/'runs'/job['id']
            try:
                directory.mkdir(parents=True,exist_ok=True)
                if is_conservative(cfg.get('policy')):
                    from conservative import analyze as conservative_analyze
                    reference_data=json.loads((run/'reference_snapshot.json').read_text()) if cfg.get('reference_snapshot_sha256') else data
                    result=conservative_analyze(job,data,encoder,refs,values,directory,reuse_roots=cfg['reuse_roots'],settings=cfg.get('conservative_settings'),reference_snapshot=reference_data,policy=cfg['policy'])
                else:result=analyze(job,data,encoder,refs,values,directory,pilot=cfg['pilot'])
                with db(run) as c:c.execute("UPDATE jobs SET status='analyzed',stats=? WHERE id=?",(json.dumps(dict(sampled=result['sampled'],auto_accepted=result['auto_accepted'],kept_short=result.get('kept_short',0),unresolved=len(result['unresolved'])+sum(not x['auto_eligible'] and x.get('disposition')!='kept_short' for x in result['candidates']))),job['id']))
                print('ANALYZED',job['id'],result['sampled'],result['auto_accepted'],flush=True)
            except Exception as e:
                traceback.print_exc()
                with db(run) as c:c.execute("UPDATE jobs SET status='analysis_failed',error=? WHERE id=?",(str(e),job['id']))
            publish(run)
        publish(run);print('ANALYSIS_WORKER_COMPLETE',shard,flush=True)


def export_worker(run,gpu):
    run,cfg,data,jobs=load_run(run);root=Path(cfg['root'])
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'snooker_frame_batch'))
    from store import Store
    budget=Store(root);owner=f'{os.getpid()}-{gpu}'
    original_cfg=json.loads((root/'config.json').read_text());pipeline=original_cfg['pipeline_dir']
    with (run/f'export-{gpu}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with db(run) as c:interrupted=[r['id'] for r in c.execute('SELECT id FROM jobs WHERE status=?',(f'export_running:{gpu}',))]
        for jid in interrupted:
            key=f'pause-refine:{run.name}:{jid}'
            with budget.db() as c:held=c.execute('SELECT owner FROM disk_reservations WHERE id=?',(key,)).fetchone()
            if held:
                old_pid=int(held['owner'].split('-')[0])
                if old_pid!=os.getpid() and Path(f'/proc/{old_pid}').exists():raise RuntimeError('previous reservation owner is still alive')
                budget.release_external(key,held['owner'])
        with db(run) as c:c.execute("UPDATE jobs SET status='analyzed' WHERE status=?",(f'export_running:{gpu}',))
        while True:
            with db(run) as c:
                c.execute('BEGIN IMMEDIATE');row=c.execute("SELECT * FROM jobs WHERE status='analyzed' ORDER BY position LIMIT 1").fetchone()
                if row is None:
                    pending=c.execute("SELECT count(*) FROM jobs WHERE status in ('analysis_pending','analysis_running')").fetchone()[0]
                    if not pending:break
                else:c.execute('UPDATE jobs SET status=? WHERE id=?',(f'export_running:{gpu}',row['id']))
            if row is None:time.sleep(5);continue
            job=jobs[row['id']];key=f"pause-refine:{run.name}:{job['id']}";amount=max(5*1024**3,2*job['bytes'])
            if not budget.reserve_external(key,owner,amount,shutil.disk_usage(root).free):
                with db(run) as c:c.execute("UPDATE jobs SET status='analyzed' WHERE id=?",(job['id'],))
                print('WAITING_DISK_OR_PAUSE',flush=True);time.sleep(10);continue
            try:
                analysis=json.loads((run/'runs'/job['id']/'analysis.json').read_text())
                def guard():
                    with budget.db() as c:
                        held=c.execute("SELECT COALESCE(SUM(bytes),0) FROM disk_reservations WHERE id!=?",(key,)).fetchone()[0]
                        held+=c.execute('SELECT COALESCE(SUM(reserved_bytes+COALESCE(post_reserved_bytes,0)),0) FROM jobs').fetchone()[0]
                    if shutil.disk_usage(root).free-held<cfg['min_free_bytes']+job['bytes']:raise OSError('disk margin')
                result=export(root,dict(job,reuse_roots=cfg.get('reuse_roots',[])),analysis,run/'runs'/job['id'],pipeline,gpu,guard)
                old_stats=json.loads(row['stats'] or '{}');old_stats.update(result)
                with db(run) as c:c.execute("UPDATE jobs SET status='complete',stats=? WHERE id=?",(json.dumps(old_stats),job['id']))
                print('EXPORTED',job['id'],result,flush=True)
            except Exception as e:
                traceback.print_exc()
                with db(run) as c:c.execute("UPDATE jobs SET status='export_failed',error=? WHERE id=?",(str(e),job['id']))
            finally:budget.release_external(key,owner)
            publish(run)
        publish(run);print('EXPORT_WORKER_COMPLETE',gpu,flush=True)


def publish(run):
    """Write a machine-readable run summary (status.json); no web pages."""
    run=Path(run)
    with (run/'status.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with sqlite3.connect((run/'queue.sqlite').as_uri()+'?mode=ro',uri=True) as c:
            c.row_factory=sqlite3.Row;rows=[dict(r) for r in c.execute('SELECT * FROM jobs ORDER BY position')]
        stats=[json.loads(r['stats']) for r in rows if r['stats']]
        atomic(run/'status.json',dict(total=len(rows),
            analyzed=sum(r['status'] not in ('analysis_pending','analysis_running') for r in rows),
            complete=sum(r['status']=='complete' for r in rows),failed=sum('failed' in r['status'] for r in rows),
            new_auto_cores=sum(x.get('auto_accepted',0) for x in stats),kept_short=sum(x.get('kept_short',0) for x in stats),
            encoded=sum(x.get('encoded',0) for x in stats),reused=sum(x.get('reused',0) for x in stats)))


if __name__=='__main__':
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='command',required=True)
    a=s.add_parser('prepare');a.add_argument('--root',required=True);a.add_argument('--snapshot',required=True);a.add_argument('--pilot',required=True);a.add_argument('--output',required=True);a.add_argument('--shards',type=int,default=2)
    a.add_argument('--policy',choices=['legacy_v1','conservative_v2','final_10min'],default='final_10min');a.add_argument('--only-job',action='append');a.add_argument('--reuse-run',action='append',default=[]);a.add_argument('--reference-snapshot')
    for name in ('analyze','export'):
        a=s.add_parser(name);a.add_argument('--run',required=True);a.add_argument('--gpu',type=int,required=True)
        if name=='analyze':a.add_argument('--shard',type=int,required=True)
    a=s.add_parser('publish');a.add_argument('--run',required=True)
    a=p.parse_args()
    if a.command=='prepare':prepare(a.root,a.snapshot,a.pilot,a.output,a.shards,a.policy,a.only_job,a.reuse_run,a.reference_snapshot)
    elif a.command=='analyze':analysis_worker(a.run,a.shard,a.gpu)
    elif a.command=='export':export_worker(a.run,a.gpu)
    else:publish(a.run)
