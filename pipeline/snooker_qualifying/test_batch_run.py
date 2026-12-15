"""Real subprocess scheduling tests; no model or GPU inference required."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from batch_run import gpu_slots, gpu_token, run_queue, prepare, stages, load_jobs

FAKE = '''import json,os,pathlib,sys,time
name,delay,mode=sys.argv[1:]
out=pathlib.Path(name);out.mkdir()
start=time.time()
if mode=='fail_once' and not pathlib.Path('failed_once').exists():
    pathlib.Path('failed_once').write_text('1');sys.exit(7)
if mode=='fail':sys.exit(8)
time.sleep(float(delay))
(out/'done.json').write_text(json.dumps(dict(start=start,end=time.time(),visible=os.environ.get('CUDA_VISIBLE_DEVICES'),pid=os.getpid())))
'''


class BatchSchedulerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name); self.fake=self.root/'fake.py'; self.fake.write_text(FAKE)

    def jobs(self,n):
        jobs=[dict(id=f'j{i}',title=f'Job {i}') for i in range(n)]
        states={j['id']:dict(status='queued',stages={}) for j in jobs}
        for j in jobs:(self.root/j['id']/'logs').mkdir(parents=True)
        return jobs,states

    def stage(self,name,resource='gpu',delay=.15,mode='ok'):
        return dict(name=name,script=str(self.fake),args=[name,str(delay),mode],resource=resource,
                    outputs=[f'{name}/done.json'],exclusive=[name])

    def run_jobs(self,jobs,states,pipeline,slots,**kwargs):
        with patch.dict(os.environ,{},clear=False):
            os.environ.pop('CUDA_VISIBLE_DEVICES',None)
            return run_queue(self.root,jobs,pipeline,states,slots,1,sys.executable,
                             poll=.01,install_signals=False,**kwargs)

    def test_multi_gpu_multi_task_and_independent_cpu_pool(self):
        jobs,states=self.jobs(7)
        pipeline=[self.stage('gpu1'),self.stage('cpu','cpu'),self.stage('gpu2')]
        self.assertEqual(self.run_jobs(jobs,states,pipeline,{0:2,1:1}),0)
        intervals=[]
        for j in jobs:
            for stage in pipeline:
                row=json.loads((self.root/j['id']/stage['name']/'done.json').read_text())
                expected='' if stage['resource']=='cpu' else str(states[j['id']]['stages'][stage['name']]['gpu'])
                self.assertEqual(row['visible'],expected)
                intervals.append((expected,row['start'],row['end']))
        peaks={key:max(sum(k==key and a<=t<b for k,a,b in intervals) for _,t,_ in intervals) for key in ('0','1','')}
        self.assertEqual(peaks['0'],2); self.assertEqual(peaks['1'],1); self.assertEqual(peaks[''],1)
        self.assertTrue(any(k=='' and any(g!='' and max(a,x)<min(b,y) for g,x,y in intervals) for k,a,b in intervals))
        self.assertTrue(all(s['status']=='completed' for s in states.values()))

    def test_failure_isolated_and_process_exit_is_failure(self):
        jobs,states=self.jobs(2)
        # Success marker means job 1 bypasses the injected first failure.
        (self.root/'j1/failed_once').write_text('1')
        pipeline=[self.stage('gpu',mode='fail_once')]
        self.assertEqual(self.run_jobs(jobs,states,pipeline,{0:2}),1)
        self.assertEqual(states['j0']['status'],'failed'); self.assertEqual(states['j1']['status'],'completed')

    def test_retry_archives_partial_directory(self):
        jobs,states=self.jobs(1); pipeline=[self.stage('gpu',mode='fail_once')]
        self.assertEqual(self.run_jobs(jobs,states,pipeline,{0:1},retries=1),0)
        self.assertEqual(states['j0']['stages']['gpu']['attempt'],2)
        self.assertTrue(list((self.root/'j0/partial').glob('gpu-*/gpu')))

    def test_resume_skips_successful_stages(self):
        jobs,states=self.jobs(1); pipeline=[self.stage('gpu'),self.stage('cpu','cpu',mode='fail_once')]
        self.assertEqual(self.run_jobs(jobs,states,pipeline,{0:1}),1)
        first=(self.root/'j0/gpu/done.json').read_bytes(); states['j0']['status']='queued'
        self.assertEqual(self.run_jobs(jobs,states,pipeline,{0:1}),0)
        self.assertEqual(first,(self.root/'j0/gpu/done.json').read_bytes())
        self.assertEqual(states['j0']['stages']['gpu']['attempt'],1)

    def test_timeout_kills_child_and_fails(self):
        jobs,states=self.jobs(1)
        self.assertEqual(self.run_jobs(jobs,states,[self.stage('gpu',delay=5)],{0:1},timeout=.1),1)
        self.assertTrue(states['j0']['stages']['gpu']['timed_out'])

    def test_cancel_does_not_launch_pending_jobs(self):
        jobs,states=self.jobs(1)
        self.assertEqual(self.run_jobs(jobs,states,[self.stage('gpu')],{0:1},stop={'requested':True}),1)
        self.assertEqual(states['j0']['status'],'cancelled'); self.assertFalse(states['j0']['stages'])

    def test_gpu_mapping_and_limits(self):
        self.assertEqual(gpu_slots('0,1',2,'1:3'),{0:2,1:3})
        self.assertEqual(gpu_token(1,{'CUDA_VISIBLE_DEVICES':'3,GPU-abc'}),'GPU-abc')
        with self.assertRaises(ValueError):gpu_slots('0,0',2)
        with self.assertRaises(ValueError):gpu_slots('0',2,'1:3')
        with self.assertRaises(ValueError):gpu_token(2,{'CUDA_VISIBLE_DEVICES':'3,4'})

    def test_pipeline_finishes_with_current_events_not_legacy_routes(self):
        p=stages(3)
        self.assertEqual([s['name'] for s in p if s['resource']=='gpu'],['scout','fine'])
        self.assertEqual(p[-1]['script'],'batch_events.py')
        self.assertIn('--batch',p[0]['args'])

    def test_prepare_rejects_changed_inputs_and_missing_completed_output(self):
        src=self.root/'video'; src.write_text('video'); model=self.root/'weights';model.write_text('weights')
        job=dict(id='real',title='Real',config=dict(source=str(src),ball_model=str(model)))
        pipeline=[self.stage('gpu')]
        states=prepare(self.root,[job],pipeline,4,False)
        with self.assertRaises(ValueError):prepare(self.root,[job],pipeline,4,False)
        with self.assertRaises(ValueError):prepare(self.root,[job],pipeline,5,True)
        states['real']['stages']['gpu']=dict(status='completed')
        (self.root/'real/job_status.json').write_text(json.dumps(states['real']))
        with self.assertRaises(ValueError):prepare(self.root,[job],pipeline,4,True)

    def test_manifest_rejects_unsafe_ids_before_creating_jobs(self):
        manifest=self.root/'manifest.json';manifest.write_text(json.dumps([dict(id='../escape',config='missing')]))
        with self.assertRaises(ValueError):load_jobs(manifest)


if __name__=='__main__':unittest.main()
