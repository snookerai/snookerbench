import json,os,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from store import Store
from manage import resume,checkpoint
from video_task import code_hash

class ControlTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name).resolve();bin=self.root/'bin';bin.mkdir();self.state=self.root/'services.json';self.log=self.root/'operations.log'
        script='''#!'''+sys.executable+'''
import json,os,sys
from pathlib import Path
args=sys.argv[1:];args.remove('--user');path=Path(os.environ['TEST_SERVICE_STATE']);state=json.loads(path.read_text());command=args[0]
with Path(os.environ['TEST_SERVICE_LOG']).open('a') as f:f.write(' '.join(args)+'\\n')
if command=='show':
 print('loaded' if 'LoadState' in args else state.get(args[1],'inactive'))
elif command in ('start','stop'):
 if command=='start' and args[1]==os.environ.get('TEST_FAIL_UNIT'):raise SystemExit(1)
 state[args[1]]='active' if command=='start' else 'inactive';path.write_text(json.dumps(state))
'''
        (bin/'systemctl').write_text(script);(bin/'systemctl').chmod(0o755)
        (bin/'nvidia-smi').write_text('#!'+sys.executable+'\nprint("0, GPU-test, NVIDIA, 24000, 9000, 0, 0")\n');(bin/'nvidia-smi').chmod(0o755)
        self.mapping=dict(gpus=['snooker-test-gpu0.service'],post='snooker-test-post.service');self.state.write_text(json.dumps({n:'inactive' for n in [*self.mapping['gpus'],self.mapping['post']]}))
        dirs=[]
        for name in ('pipeline','runner','post'):
            p=self.root/name;p.mkdir();(p/'code.py').write_text('VALUE=1');dirs.append(p)
        cfg=dict(gpus=['GPU-test'],lease_dir=str(self.root/'locks'),min_free_bytes=0,service_units=self.mapping,runtime_path=sys.executable,runner_dir=str(dirs[1]),runner_sha256=code_hash(dirs[1]),postprocess_dir=str(dirs[2]),postprocess_sha256=code_hash(dirs[2]),releases={'legacy':dict(pipeline_dir=str(dirs[0]),pipeline_sha256=code_hash(dirs[0]),options={})})
        source=self.root/'video';source.touch();self.store=Store.create(self.root/'batch',[dict(source=str(source),bytes=0,mtime_ns=source.stat().st_mtime_ns,duration=100)],cfg);self.store.pause(True)
        self.env=patch.dict(os.environ,PATH=str(bin)+os.pathsep+os.environ['PATH'],TEST_SERVICE_STATE=str(self.state),TEST_SERVICE_LOG=str(self.log));self.env.start();self.addCleanup(self.env.stop)
    def test_resume_unpauses_after_services_ready_and_second_resume_is_noop(self):
        result=resume(self.store);self.assertFalse(self.store.snapshot()['paused']);self.assertEqual(len(result['started']),2)
        before=self.log.read_text().count('start ');again=resume(self.store);self.assertTrue(again['already_running']);self.assertEqual(self.log.read_text().count('start '),before)
    def test_partial_start_failure_rolls_back_and_queue_stays_paused(self):
        with patch.dict(os.environ,TEST_FAIL_UNIT=self.mapping['post']):
            with self.assertRaises(Exception):resume(self.store)
        self.assertTrue(self.store.snapshot()['paused']);self.assertTrue(all(v=='inactive' for v in json.loads(self.state.read_text()).values()));self.assertEqual(self.store.counts()['pending'],1)
    def test_checkpoint_recovers_inflight_without_discarding_outputs(self):
        self.store.pause(False);self.store.register('GPU-test','owner',123);job,_=self.store.claim('GPU-test','owner',100*1024**3);output=Path(job['output_dir']);output.mkdir(parents=True);(output/'keep.txt').write_text('preserved')
        directory=checkpoint(self.store);self.assertTrue((Path(directory)/'queue.sqlite').is_file());self.assertEqual(self.store.counts()['pending'],1);self.assertTrue(self.store.snapshot()['paused']);self.assertEqual((output/'keep.txt').read_text(),'preserved')

    def test_post_only_resume_starts_missing_compute_and_unpauses(self):
        states=json.loads(self.state.read_text());states[self.mapping['post']]='active';self.state.write_text(json.dumps(states))
        resume(self.store);self.assertFalse(self.store.snapshot()['paused']);self.assertTrue(all(v=='active' for v in json.loads(self.state.read_text()).values()))
    def test_all_services_active_but_paused_are_unpaused(self):
        states={k:'active' for k in json.loads(self.state.read_text())};self.state.write_text(json.dumps(states))
        resume(self.store);self.assertFalse(self.store.snapshot()['paused'])
