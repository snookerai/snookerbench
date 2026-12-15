"""Real filesystem checks for exact match names and immutable media collection."""
import csv,json,tempfile,unittest
from pathlib import Path
from organize_workspace import organize,rows


class UnifiedWorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.workspace=self.root/'workspace';self.workspace.mkdir()
        self.origin=self.workspace/'origin_videos';self.origin.mkdir();(self.workspace/'downloads').mkdir()
        (self.workspace/'downloads/2026-world-championship').symlink_to('../origin_videos',target_is_directory=True)
        self.run=self.root/'final';self.run.mkdir();(self.run/'runs').mkdir()
        self.rows=[];self.jobs=[]

    def add(self,job,folder,external=False):
        parent=self.root/'external' if external else self.origin/folder
        parent.mkdir(parents=True,exist_ok=True);source=parent/(folder+'.mp4');source.write_bytes(b'original-video')
        clip=self.root/(job+'.mp4');clip.write_bytes(b'complete-game-'+job.encode())
        thumb=self.root/(job+'.jpg');thumb.write_bytes(b'jpeg')
        row=dict(job_id=job,title=folder,source=str(source),source_sha256='a'*64,frame_number='4',part='',segment_id='frame-0004',start_seconds='0',end_seconds='100',duration_seconds='100',clip_path=str(clip),thumbnail_path=str(thumb),reused_media='True')
        self.rows.append(row);self.jobs.append(dict(id=job,source=str(source),bytes=source.stat().st_size,mtime_ns=source.stat().st_mtime_ns))
        d=self.run/'runs'/job;d.mkdir()
        (d/'analysis.json').write_text(json.dumps(dict(exclusions=[],candidates=[])))
        return clip

    def freeze(self):
        (self.run/'verification.json').write_text(json.dumps(dict(status='verified',errors=[])))
        (self.run/'config.json').write_text('{}')
        (self.run/'human_snapshot.json').write_text(json.dumps(dict(jobs=self.jobs,reviews=[])))
        with (self.run/'dataset_manifest.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(self.rows[0]));w.writeheader();w.writerows(self.rows)

    def test_exact_download_names_keep_sessions_distinct_and_hardlinks_survive_old_unlink(self):
        first=self.add('s1','张安达 vs Revesz (Session 1) [uuid-one]');self.add('s2','张安达 vs Revesz (Session 2) [uuid-two]');self.freeze()
        result=organize(self.workspace,self.run)
        self.assertEqual(result['source_videos'],2)
        items=rows(self.workspace/'output/dataset_manifest.csv')
        target=Path(items[0]['clip_path'])
        self.assertIn('张安达 vs Revesz (Session 1) [uuid-one]',str(target))
        self.assertTrue(target.samefile(first));first.unlink();self.assertEqual(target.read_bytes(),b'complete-game-s1')
        self.assertTrue((self.workspace/items[1]['workspace_clip_path']).is_file())

    def test_youtube_full_match_is_not_fuzzy_matched_to_official_sessions(self):
        self.add('wst','Wilson vs Moody (Session 1) [wst-id]');self.add('yt','Wilson vs Moody Full Match [aso8u4oKi9c]',external=True);self.freeze()
        organize(self.workspace,self.run)
        items=rows(self.workspace/'output/dataset_manifest.csv')
        self.assertEqual({r['provider'] for r in items},{'wst','youtube'})
        self.assertEqual(items[1]['download_relative_path'],'')
        self.assertNotEqual(items[0]['match_name'],items[1]['match_name'])

    def test_resume_preserves_media_inode_and_rejects_foreign_files(self):
        self.add('s1','Example [id]');self.freeze();organize(self.workspace,self.run)
        target=self.workspace/'output/Example [id]/games/frame-0004.mp4';stamp=target.stat()
        organize(self.workspace,self.run)
        self.assertEqual((target.stat().st_ino,target.stat().st_mtime_ns),(stamp.st_ino,stamp.st_mtime_ns))
        target.unlink();target.write_bytes(b'foreign')
        with self.assertRaises(FileExistsError):organize(self.workspace,self.run)
        self.assertEqual(target.read_bytes(),b'foreign')

    def test_two_different_sources_cannot_share_one_download_folder(self):
        self.add('s1','Example [id]');self.add('s2','Example [id]');self.freeze()
        with self.assertRaises(ValueError):organize(self.workspace,self.run)
        self.assertFalse((self.workspace/'output').exists())

    def test_changed_original_video_is_rejected_before_any_output_is_created(self):
        self.add('s1','Example [id]');self.freeze()
        Path(self.jobs[0]['source']).write_bytes(b'changed-source-with-a-different-size')
        with self.assertRaises(ValueError):organize(self.workspace,self.run)
        self.assertFalse((self.workspace/'output').exists())

    def test_same_size_source_with_changed_mtime_is_rejected(self):
        import os
        self.add('s1','Example [id]');self.freeze()
        source=Path(self.jobs[0]['source']);old=source.stat()
        source.write_bytes(b'X'*old.st_size)
        # Filesystems can coalesce rapid writes into the same timestamp tick.
        os.utime(source,ns=(old.st_atime_ns,old.st_mtime_ns+1_000_000_000))
        with self.assertRaises(ValueError):organize(self.workspace,self.run)
        self.assertFalse((self.workspace/'output').exists())

    def test_new_run_uses_explicit_version_and_preserves_old_collection(self):
        self.add('s1','Example [id]');self.freeze();organize(self.workspace,self.run)
        old=(self.workspace/'output/collection.json').read_bytes()
        (self.run/'config.json').write_text('{"new":true}')
        organize(self.workspace,self.run,output_name='output-v2')
        self.assertEqual((self.workspace/'output/collection.json').read_bytes(),old)
        item=rows(self.workspace/'output-v2/dataset_manifest.csv')[0]
        self.assertTrue(item['workspace_clip_path'].startswith('output-v2/'))

    def test_run_directory_can_relocate_with_compatible_alias_and_identical_content(self):
        self.add('s1','Example [id]');self.freeze();organize(self.workspace,self.run)
        target=self.root/'storage'/'final';target.parent.mkdir()
        self.run.rename(target);self.run.symlink_to(target,target_is_directory=True)
        result=organize(self.workspace,self.run)
        self.assertEqual(result['new_hardlinks'],0)
        self.assertEqual(result['existing_hardlinks'],2)

    def test_changed_source_or_changed_run_cannot_silently_resume(self):
        self.add('s1','Example [id]');self.freeze();organize(self.workspace,self.run)
        (self.run/'config.json').write_text('{"changed":true}')
        with self.assertRaises(ValueError):organize(self.workspace,self.run)

if __name__=='__main__':unittest.main()
