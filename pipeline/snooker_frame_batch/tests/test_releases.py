import json,tempfile,unittest,sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from store import Store
from releases import prepare_upgrade
from video_task import code_hash

class ReleaseTests(unittest.TestCase):
    def test_upgrade_preserves_legacy_checkpoint_and_completed_output_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);old=root/'old';old.mkdir();(old/'pipeline.py').write_text('OLD=1')
            sources=[]
            for i in range(4):
                p=root/f'{i}.mp4';p.write_bytes(b'input');sources.append(dict(source=str(p.resolve()),bytes=5,mtime_ns=p.stat().st_mtime_ns,duration=100))
            cfg=dict(gpus=['GPU-test'],lease_dir=str(root/'locks'),min_free_bytes=0,pipeline_dir=str(old),pipeline_sha256=code_hash(old),options=dict(profile='auto',width=1280))
            s=Store.create(root/'batch',sources,cfg);s.pause(True)
            with s.db() as c:jobs=[dict(j) for j in c.execute('SELECT * FROM jobs ORDER BY position')]
            for i,job in enumerate(jobs[:3]):
                directory=s.root/'runs'/job['id'];directory.mkdir(parents=True);state=dict(identity=dict(source=job['source'],size=5,mtime_ns=job['mtime_ns']),source_sha256=hashlib.sha256(b'input').hexdigest(),status='failed' if i==2 else 'running')
                (directory/'run.json').write_text(json.dumps(state))
            original=(s.root/'runs'/jobs[0]['id']/'run.json').read_bytes()
            with s.db() as c:
                c.execute("UPDATE jobs SET status='complete' WHERE id=?",(jobs[1]['id'],));c.execute("UPDATE jobs SET status='failed',error='scoreboard auto calibration failed' WHERE id=?",(jobs[2]['id'],))
            new=root/'new';new.mkdir();(new/'pipeline.py').write_text('NEW=2')
            runner=root/'runner';runner.mkdir();(runner/'worker.py').write_text('PASS=1')
            post=root/'post';post.mkdir();(post/'process.py').write_text('PASS=1')
            result=prepare_upgrade(s,new,runner,post)
            with s.db() as c:after=[dict(j) for j in c.execute('SELECT * FROM jobs ORDER BY position')]
            self.assertEqual(after[0]['release_id'],'legacy');self.assertEqual((Path(after[0]['output_dir'])/'run.json').read_bytes(),original)
            self.assertEqual(after[1]['status'],'complete');self.assertEqual(after[1]['post_status'],'pending')
            self.assertEqual(after[2]['status'],'pending');self.assertEqual(after[2]['release_id'],'v2');self.assertNotEqual(after[2]['output_dir'],str(s.root/'runs'/jobs[2]['id']))
            self.assertEqual(after[3]['release_id'],'v2');self.assertEqual(len(result['retry_planned']),1)
            self.assertEqual(prepare_upgrade(s,new,runner,post)['retry_planned'],[])
            # A new version may replace only jobs without real work, including imported extraction seeds.
            (new/'pipeline.py').write_text('NEW=3')
            upgraded=prepare_upgrade(s,new,runner,post,'v3',promote_unstarted=True)
            with s.db() as c:third=[dict(j) for j in c.execute('SELECT * FROM jobs ORDER BY position')]
            self.assertEqual(third[0]['release_id'],'legacy');self.assertEqual(third[1]['release_id'],'legacy')
            self.assertEqual(third[2]['release_id'],'v3');self.assertEqual(third[3]['release_id'],'v3')
            self.assertEqual(len(upgraded['promoted_unstarted']),2)
