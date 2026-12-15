"""Immutable releases and explicit retry planning without rewriting old evidence."""
import hashlib,json,shutil,uuid
from contextlib import ExitStack
from pathlib import Path
from gpu import gpu_lease
from store import now
from status import atomic
from video_task import code_hash

KNOWN_FAILURES=('scoreboard auto calibration failed','score continuity','local OCR failed')

def output_dir(store,job):return Path(job.get('output_dir') or store.root/'runs'/job['id'])

def release_for(config,job):
    name=job.get('release_id') or 'legacy'
    return config.get('releases',{}).get(name,dict(pipeline_dir=config['pipeline_dir'],pipeline_sha256=config['pipeline_sha256'],options=config['options']))

def import_cache(store,job,target,release):
    old=output_dir(store,job);target=Path(target);target.mkdir(parents=True,exist_ok=True)
    index=old/'coarse/images.json'
    if index.exists() and not (target/'coarse/images.json').exists():
        settings=json.loads(index.read_text())['settings']
        if (settings.get('source'),settings.get('bytes'),settings.get('mtime'),settings.get('width'))==(job['source'],job['bytes'],job['mtime_ns'],release['options'].get('width',1280)):
            (target/'coarse').mkdir(exist_ok=True);shutil.copy2(index,target/'coarse/images.json')
    oldrun=old/'run.json'
    if oldrun.exists() and not (target/'run.json').exists() and release['options'].get('profile','auto') in ('auto','wst_red','wst_yellow'):
        prior=json.loads(oldrun.read_text());identity=prior.get('identity',{});sha=prior.get('source_sha256')
        if (identity.get('source'),identity.get('size'),identity.get('mtime_ns'))==(job['source'],job['bytes'],job['mtime_ns']) and isinstance(sha,str) and len(sha)==64:
            config={k:v for k,v in release['options'].items() if k not in ('resume','gpu_index')}
            new=dict(status='pending',phase='validated_cache_import',created_at=now(),source_sha256=sha,
                identity=dict(source=job['source'],size=job['bytes'],mtime_ns=job['mtime_ns'],config=config,code_sha256=release['pipeline_sha256']),cache_imported_from=str(old))
            atomic(target/'run.json',json.dumps(new,ensure_ascii=False,indent=2))

def retry_job(store,job,release_id):
    if job['status']!='failed' or not any(k in (job.get('error') or '') for k in KNOWN_FAILURES):return False
    if job.get('release_id')==release_id:return False
    release=store.config['releases'][release_id];target=store.root/'runs'/job['id']/'retries'/release_id
    import_cache(store,job,target,release)
    with store.db() as c:
        c.execute('BEGIN IMMEDIATE')
        row=c.execute('SELECT status,release_id FROM jobs WHERE id=?',(job['id'],)).fetchone()
        if row['status']!='failed' or row['release_id']==release_id:return False
        changed=c.execute("UPDATE jobs SET status='pending',error=NULL,owner=NULL,gpu_uuid=NULL,reserved_bytes=0,release_id=?,output_dir=?,post_status='blocked',post_owner=NULL WHERE id=?",(release_id,str(target),job['id'])).rowcount
        store.event(c,'retry_planned',job['id'],dict(previous_output=str(output_dir(store,job)),previous_error=job.get('error'),previous_release=job.get('release_id'),release=release_id,output=str(target)))
    return bool(changed)

def prepare_upgrade(store,pipeline_dir,runner_dir,post_dir,name='v2',retry_known=True,promote_unstarted=False):
    if not name or any(x not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for x in name):raise ValueError('invalid release name')
    cfg=store.config
    with ExitStack() as locks:
        for gpu in cfg['gpus']:locks.enter_context(gpu_lease(cfg['lease_dir'],gpu))
        with store.db() as c:
            if c.execute("SELECT value FROM meta WHERE key='paused'").fetchone()[0]!='true':raise ValueError('pause and stop workers before upgrade')
            if c.execute("SELECT 1 FROM jobs WHERE status='running' OR post_status='running'").fetchone():raise ValueError('checkpoint active jobs first')
        target=store.root/'releases'/name
        folders={'snooker_frame_splitter':Path(pipeline_dir),'snooker_frame_batch':Path(runner_dir),'snooker_intermission':Path(post_dir)}
        if target.exists():
            for folder,source in folders.items():
                if code_hash(target/folder)!=code_hash(source):raise ValueError('release name already exists with different code; choose a new name')
        else:
            temp=target.with_name('.'+name+'-'+uuid.uuid4().hex);temp.mkdir(parents=True)
            for folder,source in folders.items():shutil.copytree(source,temp/folder,ignore=shutil.ignore_patterns('tests','__pycache__','*.pyc'))
            temp.replace(target)
        legacy=dict(pipeline_dir=cfg['pipeline_dir'],pipeline_sha256=cfg['pipeline_sha256'],options=cfg['options'])
        release=dict(pipeline_dir=str(target/'snooker_frame_splitter'),pipeline_sha256=code_hash(target/'snooker_frame_splitter'),options=dict(cfg['options']))
        updated=dict(cfg,releases=dict(cfg.get('releases',{}),legacy=cfg.get('releases',{}).get('legacy',legacy),**{name:release}),default_release=name,
            runner_dir=str(target/'snooker_frame_batch'),runner_sha256=code_hash(target/'snooker_frame_batch'),postprocess_dir=str(target/'snooker_intermission'),postprocess_sha256=code_hash(target/'snooker_intermission'),postprocess_enabled=True)
        atomic(store.root/'config.json',json.dumps(updated,ensure_ascii=False,indent=2));store.config=updated
        with store.db() as c:
            rows=[dict(r) for r in c.execute('SELECT * FROM jobs')]
            for job in rows:
                if job.get('release_id'):continue
                directory=Path(job['external_run']) if job['status']=='already_complete' and job.get('external_run') else store.root/'runs'/job['id'];exists=(directory/'run.json').exists()
                selected='legacy' if exists or job['status'] in ('complete','already_complete','failed') else name
                c.execute('UPDATE jobs SET release_id=?,output_dir=? WHERE id=?',(selected,str(directory),job['id']))
            c.execute("UPDATE jobs SET post_status='pending' WHERE status IN ('complete','already_complete') AND post_status='blocked'")
            store.event(c,'release_prepared',None,dict(release=name,code_sha256=release['pipeline_sha256']))
        promoted=[]
        if promote_unstarted:
            with store.db() as c:waiting=[dict(j) for j in c.execute("SELECT * FROM jobs WHERE status='pending'")]
            for job in waiting:
                if job.get('release_id')==name:continue
                old=output_dir(store,job);state=json.loads((old/'run.json').read_text()) if (old/'run.json').exists() else None
                if state is not None and (state.get('phase')!='validated_cache_import' or state.get('status')!='pending'):continue
                target=old if state is None and not (old/'coarse').exists() else store.root/'runs'/job['id']/'retries'/name
                if target!=old:import_cache(store,job,target,release)
                with store.db() as c:
                    c.execute('BEGIN IMMEDIATE')
                    changed=c.execute("UPDATE jobs SET release_id=?,output_dir=? WHERE id=? AND status='pending' AND release_id=?",(name,str(target),job['id'],job['release_id'])).rowcount
                    if changed:store.event(c,'unstarted_release_promoted',job['id'],dict(previous_release=job['release_id'],previous_output=str(old),release=name,output=str(target)))
                if changed:promoted.append(job['id'])
        retried=[]
        if retry_known:
            with store.db() as c:failed=[dict(j) for j in c.execute("SELECT * FROM jobs WHERE status='failed'")]
            for job in failed:
                if retry_job(store,job,name):retried.append(job['id'])
        return dict(release=name,release_dir=str(store.root/'releases'/name),retry_planned=retried,promoted_unstarted=promoted,counts=store.counts())
