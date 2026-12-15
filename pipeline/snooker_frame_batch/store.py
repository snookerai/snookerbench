"""Transactional whole-video queue; one writer transaction per claim."""
from collections import Counter
from contextlib import contextmanager
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3

GIB=1024**3
STATUSES=('pending','running','complete','already_complete','failed')

def now():return datetime.now(timezone.utc).isoformat()

def job_id(source):
    p=Path(source)
    return re.sub(r'[^\w.-]+','_',p.stem)[:80]+'-'+hashlib.sha256(str(p).encode()).hexdigest()[:10]

class Store:
    def __init__(self,root):
        self.root=Path(root).resolve();self.path=self.root/'queue.sqlite'
        self.config=json.loads((self.root/'config.json').read_text())
        self.ensure_schema()

    def ensure_schema(self):
        with self.db() as c:
            columns={r[1] for r in c.execute('PRAGMA table_info(jobs)')}
            if not columns:return
            additions={'release_id':'TEXT','output_dir':'TEXT','post_status':"TEXT DEFAULT 'blocked'",'post_owner':'TEXT','post_output':'TEXT','post_error':'TEXT','post_reserved_bytes':'INTEGER DEFAULT 0'}
            c.execute('CREATE TABLE IF NOT EXISTS disk_reservations(id TEXT PRIMARY KEY,owner TEXT,bytes INTEGER,updated_at TEXT)')
            for name,kind in additions.items():
                if name not in columns:c.execute(f'ALTER TABLE jobs ADD COLUMN {name} {kind}')

    @classmethod
    def create(cls,root,rows,config,completed=None):
        root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
        if (root/'queue.sqlite').exists() or (root/'config.json').exists():raise FileExistsError('queue already exists; use its existing workers/status commands')
        (root/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2))
        completed={str(Path(k).resolve()):v for k,v in (completed or {}).items()}
        obj=cls(root)
        with obj.db() as c:
            c.execute('PRAGMA journal_mode=WAL')
            c.executescript('''
            CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT);
            INSERT INTO meta VALUES('paused','false');
            CREATE TABLE jobs(id TEXT PRIMARY KEY,position INTEGER,source TEXT UNIQUE,title TEXT,bytes INTEGER,mtime_ns INTEGER,duration REAL,status TEXT,gpu_uuid TEXT,owner TEXT,reserved_bytes INTEGER DEFAULT 0,attempts INTEGER DEFAULT 0,started_at TEXT,finished_at TEXT,error TEXT,external_run TEXT);
            CREATE TABLE workers(gpu_uuid TEXT PRIMARY KEY,owner TEXT,pid INTEGER,status TEXT,message TEXT,updated_at TEXT);
            CREATE TABLE events(seq INTEGER PRIMARY KEY AUTOINCREMENT,time TEXT,kind TEXT,job_id TEXT,details TEXT);
            ''')
            for i,row in enumerate(rows):
                source=str(Path(row['source']).resolve());external=(completed or {}).get(source)
                c.execute('INSERT INTO jobs(id,position,source,title,bytes,mtime_ns,duration,status,external_run) VALUES(?,?,?,?,?,?,?,?,?)',
                    (job_id(source),i,source,row.get('title',Path(source).stem),row['bytes'],row['mtime_ns'],row['duration'],'already_complete' if external else 'pending',external))
        obj.ensure_schema()
        return obj

    @contextmanager
    def db(self):
        c=sqlite3.connect(self.path,timeout=30);c.row_factory=sqlite3.Row;c.execute('PRAGMA busy_timeout=30000')
        try:yield c;c.commit()
        except BaseException:c.rollback();raise
        finally:c.close()

    def event(self,c,kind,job,details):
        c.execute('INSERT INTO events(time,kind,job_id,details) VALUES(?,?,?,?)',(now(),kind,job,json.dumps(details,ensure_ascii=False)))

    def register(self,gpu,owner,pid):
        # Caller must hold the global GPU flock. A previous owner can no longer run.
        with self.db() as c:
            c.execute('BEGIN IMMEDIATE')
            old=c.execute("SELECT id FROM jobs WHERE status='running' AND gpu_uuid=?",(gpu,)).fetchall()
            c.execute("UPDATE jobs SET status='pending',owner=NULL,gpu_uuid=NULL,reserved_bytes=0,error='recovered interrupted worker' WHERE status='running' AND gpu_uuid=?",(gpu,))
            for row in old:self.event(c,'recover',row['id'],dict(gpu=gpu,new_owner=owner))
            c.execute('INSERT OR REPLACE INTO workers VALUES(?,?,?,?,?,?)',(gpu,owner,pid,'starting','',now()))

    def worker_state(self,gpu,owner,status,message=''):
        with self.db() as c:c.execute('UPDATE workers SET status=?,message=?,updated_at=? WHERE gpu_uuid=? AND owner=?',(status,message,now(),gpu,owner))

    def claim(self,gpu,owner,free_bytes):
        with self.db() as c:
            c.execute('BEGIN IMMEDIATE')
            worker=c.execute('SELECT owner FROM workers WHERE gpu_uuid=?',(gpu,)).fetchone()
            if worker is None or worker['owner']!=owner:raise RuntimeError('worker ownership changed')
            if c.execute("SELECT value FROM meta WHERE key='paused'").fetchone()[0]=='true':return None,'paused'
            if c.execute("SELECT 1 FROM jobs WHERE status='running' AND gpu_uuid=?",(gpu,)).fetchone():return None,'already_running'
            reserved=c.execute("SELECT COALESCE(SUM(reserved_bytes+COALESCE(post_reserved_bytes,0)),0) FROM jobs").fetchone()[0]+c.execute('SELECT COALESCE(SUM(bytes),0) FROM disk_reservations').fetchone()[0]
            pending=c.execute("SELECT * FROM jobs WHERE status='pending' ORDER BY position").fetchall()
            for row in pending:
                try:
                    s=Path(row['source']).stat()
                    if (s.st_size,s.st_mtime_ns)!=(row['bytes'],row['mtime_ns']):raise ValueError('source changed since inventory')
                except (OSError,ValueError) as e:
                    c.execute("UPDATE jobs SET status='failed',error=?,finished_at=? WHERE id=?",(str(e),now(),row['id']));self.event(c,'source_rejected',row['id'],str(e));continue
                need=max(5*GIB,2*row['bytes'])+GIB
                if free_bytes-reserved-need<self.config.get('min_free_bytes',100*GIB):continue
                c.execute("UPDATE jobs SET status='running',gpu_uuid=?,owner=?,reserved_bytes=?,attempts=attempts+1,started_at=?,finished_at=NULL,error=NULL WHERE id=?",(gpu,owner,need,now(),row['id']))
                release=row['release_id'] or ('legacy' if (self.root/'runs'/row['id']/'run.json').exists() else self.config.get('default_release','legacy'))
                directory=row['output_dir'] or str(self.root/'runs'/row['id'])
                c.execute('UPDATE jobs SET release_id=?,output_dir=? WHERE id=?',(release,directory,row['id']))
                self.event(c,'claim',row['id'],dict(gpu=gpu,owner=owner,reserved_bytes=need))
                return dict(c.execute('SELECT * FROM jobs WHERE id=?',(row['id'],)).fetchone()),'claimed'
            remain=c.execute("SELECT COUNT(*) FROM jobs WHERE status='pending'").fetchone()[0]
            return None,'waiting_disk' if remain else 'empty'

    def finish(self,job,owner,status,error=None):
        if status not in ('complete','failed'):raise ValueError('invalid terminal state')
        with self.db() as c:
            c.execute('BEGIN IMMEDIATE')
            result=c.execute("UPDATE jobs SET status=?,error=?,finished_at=?,reserved_bytes=0 WHERE id=? AND owner=? AND status='running'",(status,error,now(),job,owner))
            if result.rowcount:
                if status=='complete' and self.config.get('postprocess_enabled'):c.execute("UPDATE jobs SET post_status='pending' WHERE id=? AND post_status!='complete'",(job,))
                self.event(c,status,job,dict(owner=owner,error=error))
            return bool(result.rowcount)

    def counts(self):
        with self.db() as c:return dict({s:0 for s in STATUSES},**dict(c.execute('SELECT status,COUNT(*) FROM jobs GROUP BY status').fetchall()))

    def snapshot(self):
        with self.db() as c:
            c.execute('BEGIN')
            jobs=[dict(r) for r in c.execute('SELECT * FROM jobs ORDER BY position')]
            workers=[dict(r) for r in c.execute('SELECT * FROM workers ORDER BY gpu_uuid')]
            paused=c.execute("SELECT value FROM meta WHERE key='paused'").fetchone()[0]=='true'
        counts=dict({s:0 for s in STATUSES},**Counter(j['status'] for j in jobs))
        for j in jobs:
            p=Path(j['output_dir'])/'run.json' if j.get('output_dir') else self.root/'runs'/j['id']/'run.json'
            if p.exists():
                try:
                    r=json.loads(p.read_text());j['progress']={k:r.get(k) for k in ('phase','scanned','total','refine_state','frame_count','frames','exported','error','updated_at')}
                except (OSError,ValueError):j['progress']=dict(phase='reading_progress')
            if j.get('post_output'):
                try:
                    state=json.loads((Path(j['post_output'])/'run.json').read_text())
                    j['post_progress']={k:state.get(k) for k in ('phase','games','separated','needs_review','intermission_seconds','score_observations','valid_score_observations')}
                except (OSError,ValueError):pass
        return dict(updated_at=now(),paused=paused,counts=counts,post_counts=dict(Counter(j['post_status'] for j in jobs if j['status'] in ('complete','already_complete'))),workers=workers,jobs=jobs)

    def pause(self,enabled):
        with self.db() as c:c.execute("UPDATE meta SET value=? WHERE key='paused'",('true' if enabled else 'false',))

    def recover_posts(self):
        # Caller holds postprocess.lock after the service cgroup has been stopped.
        with self.db() as c:c.execute("UPDATE jobs SET post_status='pending',post_owner=NULL,post_reserved_bytes=0 WHERE post_status='running'")

    def claim_post(self,owner,free_bytes=None):
        with self.db() as c:
            c.execute('BEGIN IMMEDIATE')
            if c.execute("SELECT value FROM meta WHERE key='paused'").fetchone()[0]=='true':return None
            if c.execute("SELECT 1 FROM jobs WHERE post_status='running'").fetchone():return None
            row=c.execute("SELECT * FROM jobs WHERE status IN ('complete','already_complete') AND post_status='pending' ORDER BY position").fetchone()
            if row is None:return None
            if free_bytes is None:
                import shutil
                free_bytes=shutil.disk_usage(self.root).free
            held=c.execute("SELECT COALESCE(SUM(reserved_bytes+COALESCE(post_reserved_bytes,0)),0) FROM jobs").fetchone()[0]+c.execute('SELECT COALESCE(SUM(bytes),0) FROM disk_reservations').fetchone()[0]
            need=max(5*GIB,2*row['bytes'])+GIB
            if free_bytes-held-need<self.config.get('min_free_bytes',100*GIB):return None
            c.execute("UPDATE jobs SET post_status='running',post_owner=?,post_error=NULL,post_reserved_bytes=? WHERE id=?",(owner,need,row['id']))
            self.event(c,'post_claim',row['id'],dict(owner=owner,reserved_bytes=need));return dict(c.execute('SELECT * FROM jobs WHERE id=?',(row['id'],)).fetchone())

    def finish_post(self,job,owner,status,output=None,error=None):
        if status not in ('complete','failed'):raise ValueError('invalid postprocess status')
        with self.db() as c:
            c.execute('BEGIN IMMEDIATE')
            changed=c.execute("UPDATE jobs SET post_status=?,post_output=?,post_error=?,post_reserved_bytes=0 WHERE id=? AND post_owner=? AND post_status='running'",(status,output,error,job,owner)).rowcount
            if changed:self.event(c,'post_'+status,job,dict(owner=owner,error=error,output=output))
            return bool(changed)

    def reserve_external(self,key,owner,amount,free_bytes):
        if not key or amount<=0:raise ValueError('invalid external reservation')
        with self.db() as c:
            c.execute('BEGIN IMMEDIATE')
            if c.execute("SELECT value FROM meta WHERE key='paused'").fetchone()[0]=='true':return False
            old=c.execute('SELECT owner FROM disk_reservations WHERE id=?',(key,)).fetchone()
            if old and old['owner']!=owner:return False
            held=c.execute("SELECT COALESCE(SUM(reserved_bytes+COALESCE(post_reserved_bytes,0)),0) FROM jobs").fetchone()[0]
            held+=c.execute('SELECT COALESCE(SUM(bytes),0) FROM disk_reservations WHERE id!=?',(key,)).fetchone()[0]
            if free_bytes-held-amount<self.config.get('min_free_bytes',100*GIB):return False
            c.execute('INSERT OR REPLACE INTO disk_reservations VALUES(?,?,?,?)',(key,owner,amount,now()));return True

    def release_external(self,key,owner):
        with self.db() as c:return bool(c.execute('DELETE FROM disk_reservations WHERE id=? AND owner=?',(key,owner)).rowcount)

    def clear_external_prefix(self,prefix):
        # Caller owns the corresponding service lock after cgroup cleanup.
        if not prefix:raise ValueError('empty reservation prefix')
        with self.db() as c:c.execute('DELETE FROM disk_reservations WHERE substr(id,1,?)=?',(len(prefix),prefix))
