import json,shutil,subprocess,sys,tempfile,unittest
from pathlib import Path

TOOLS=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(TOOLS/'snooker_frame_batch'))
sys.path.insert(0,str(TOOLS/'snooker_frame_splitter'))
from store import Store
from video_task import code_hash
import media

@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg required')
class PostWorkerTests(unittest.TestCase):
    def test_fresh_child_checks_completed_games_and_does_not_reprocess_on_resume(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t).resolve();source=root/'source.mp4'
            subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=160x90:rate=25','-f','lavfi','-i','anullsrc=r=48000:cl=stereo','-t','6','-c:v','libx264','-threads','1','-g','5','-keyint_min','5','-sc_threshold','0','-c:a','aac',str(source)],check=True)
            pipeline=TOOLS/'snooker_frame_splitter';post=TOOLS/'snooker_intermission'
            cfg=dict(pipeline_dir=str(pipeline),pipeline_sha256=code_hash(pipeline),options={},postprocess_dir=str(post),postprocess_sha256=code_hash(post),postprocess_enabled=True,min_free_bytes=0,gpus=['GPU-test'])
            stat=source.stat();s=Store.create(root/'batch',[dict(source=str(source),bytes=stat.st_size,mtime_ns=stat.st_mtime_ns,duration=6)],cfg)
            s.register('GPU-test','owner',1);job,_=s.claim('GPU-test','owner',100*1024**3)
            out=Path(job['output_dir']);out.mkdir(parents=True);sha=media.digest(source)
            frames=[dict(frame_number=i,start_seconds=a,end_seconds=b,actual_start_seconds=a,actual_end_seconds=b,frame_score=[i-1,0]) for i,(a,b) in enumerate(((0,3),(3,6)),1)]
            exports=[media.export_interval(source,f,out/'clips',source_sha=sha) for f in frames]
            for name,value in [('run.json',dict(status='complete',source_sha256=sha)),('plan.json',dict(frames=frames)),('coarse_reads.json',[dict(seconds=i,valid=True,table_present=True,left=0,right=0) for i in range(6)]),('exports.json',exports)]: (out/name).write_text(json.dumps(value))
            all_reads=json.loads((out/'coarse_reads.json').read_text())+[dict(seconds=.5,left=0,right=0,points_left=7,points_right=0,raw_counter='0(19)0')]
            (out/'all_reads.json').write_text(json.dumps(all_reads))
            s.finish(job['id'],'owner','complete')
            command=[sys.executable,str(TOOLS/'snooker_frame_batch/post_worker.py'),'--root',str(s.root)]
            subprocess.run(command,check=True,timeout=60,capture_output=True,text=True)
            item=s.snapshot()['jobs'][0];self.assertEqual((item['status'],item['post_status']),('complete','complete'))
            result=Path(item['post_output']);segments=json.loads((result/'segments.json').read_text())
            import csv
            with (result/'scoreboard.csv').open() as file: scores=list(csv.DictReader(file))
            self.assertEqual(len(scores),7);self.assertTrue(any(x['seconds']=='0.5' and x['points_left']=='7' for x in scores))
            self.assertEqual(len(segments),2);self.assertTrue(all(x['reused_original'] for x in segments));self.assertFalse((result/'games'/'clips').exists())
            mtime=(result/'segments.json').stat().st_mtime_ns
            subprocess.run(command,check=True,timeout=60,capture_output=True,text=True)
            self.assertEqual((result/'segments.json').stat().st_mtime_ns,mtime)
