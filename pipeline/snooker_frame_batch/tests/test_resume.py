import hashlib,json,subprocess,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from store import Store
from recovery import quarantine_unreceipted
from video_task import code_hash

class ResumeTests(unittest.TestCase):
    def test_partial_publication_is_preserved_and_receipted_files_are_untouched(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);clips=root/'clips';clips.mkdir()
            for name in ('frame-0001.mp4','frame-0001.jpg','frame-0002.mp4','frame-0002.json'): (clips/name).write_text(name)
            moved=quarantine_unreceipted(root)
            self.assertEqual(len(moved),2);self.assertTrue((clips/'frame-0002.mp4').is_file());self.assertTrue((clips/'frame-0002.json').is_file());self.assertEqual(quarantine_unreceipted(root),[])
    def test_fresh_subprocess_uses_each_release_not_previous_import(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);source=root/'source';source.touch()
            for version in ('old','new'):
                release=root/version;release.mkdir();(release/'pipeline.py').write_text(f"def process_video(source,output,options):\n return dict(status='complete',release='{version}')\n")
                spec=root/(version+'.json');spec.write_text(json.dumps(dict(pipeline_dir=str(release),pipeline_sha256=code_hash(release),source=str(source),output=str(root/('out-'+version)),options={})));result=root/(version+'-result.json')
                subprocess.run([sys.executable,str(Path(__file__).resolve().parents[1]/'video_task.py'),'--spec',str(spec),'--result',str(result)],check=True)
                self.assertEqual(json.loads(result.read_text())['result']['release'],version)
    def test_release_paths_survive_recovery_and_completed_job_gets_postprocessing(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);source=root/'video';source.touch();row=dict(source=str(source),bytes=0,mtime_ns=source.stat().st_mtime_ns,duration=100)
            s=Store.create(root/'batch',[row],dict(min_free_bytes=0,default_release='v2',postprocess_enabled=True))
            s.register('GPU-1','old',1);job,_=s.claim('GPU-1','old',100*1024**3);self.assertEqual(job['release_id'],'v2')
            output=job['output_dir'];s.register('GPU-1','new',2);job,_=s.claim('GPU-1','new',100*1024**3);self.assertEqual(job['output_dir'],output)
            s.finish(job['id'],'new','complete');post=s.claim_post('post-owner');self.assertEqual(post['id'],job['id']);self.assertFalse(s.finish_post(job['id'],'stale','complete'));self.assertTrue(s.finish_post(job['id'],'post-owner','complete'))
            self.assertIsNone(s.claim_post('post-owner'))
