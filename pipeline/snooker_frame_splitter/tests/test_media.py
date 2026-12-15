import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg required')
class MediaTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.source=self.root/'video.mp4'
        subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=s=160x90:r=10:d=4','-f','lavfi','-i','sine=duration=4',
            '-c:v','libx264','-g','10','-keyint_min','10','-sc_threshold','0','-c:a','aac','-shortest',str(self.source)],check=True)

    def test_keyframe_scan_preserves_actual_timestamps(self):
        api=importlib.import_module('media')
        rows=api.extract_images(self.source,self.root/'images',mode='keyframes')
        self.assertEqual([round(r['seconds'],3) for r in rows],[0.,1.,2.,3.])
        self.assertTrue(all(Path(r['image']).is_file() for r in rows))
        self.assertEqual(api.extract_images(self.source,self.root/'images',mode='keyframes'),rows)

    def test_long_video_uses_integer_pts_not_rounded_log_seconds(self):
        api=importlib.import_module('media')
        log='[Parsed_showinfo_1] config in time_base: 1/1000, frame_rate: 25/1\n[Parsed_showinfo_1] n:3026 pts:15517960 pts_time:15518 pos:123\n[Parsed_showinfo_1] n:3027 pts:15518000 pts_time:15518 pos:456'
        self.assertEqual(api.showinfo_timestamps(log),[15517.96,15518.])

    def test_cpu_export_has_audio_and_exact_requested_duration(self):
        api=importlib.import_module('media');out=self.root/'export';out.mkdir()
        row=api.export_interval(self.source,dict(frame_number=1,start_seconds=1.,end_seconds=3.),out,encoder='libx264')
        probe=api.probe(row['clip_path'])
        self.assertTrue(probe['has_audio']);self.assertAlmostEqual(probe['duration'],2.,delta=.15)
        self.assertEqual(probe['width'],160)
        before=Path(row['clip_path']).stat().st_mtime_ns
        self.assertTrue(api.export_interval(self.source,dict(frame_number=1,start_seconds=1.,end_seconds=3.),out,encoder='libx264')['reused'])
        self.assertEqual(before,Path(row['clip_path']).stat().st_mtime_ns)

    def test_refinement_keeps_source_timestamps_after_seek(self):
        api=importlib.import_module('media')
        rows=api.extract_images(self.source,self.root/'refine',mode='regular',start=1.,end=3.,interval=1)
        self.assertEqual([round(r['seconds'],3) for r in rows],[1.,2.])

    def test_copy_export_snaps_to_prior_keyframe_and_reports_actual_start(self):
        api=importlib.import_module('media');out=self.root/'copy';out.mkdir()
        row=api.export_interval(self.source,dict(frame_number=1,start_seconds=1.4,end_seconds=3.),out,encoder='copy')
        self.assertEqual(row['actual_start_seconds'],1.)
        self.assertEqual(row['requested_start_seconds'],1.4)
        self.assertTrue(api.probe(row['clip_path'])['has_audio'])

    def test_completed_media_corruption_is_not_silently_reused(self):
        api=importlib.import_module('media');out=self.root/'bad';out.mkdir();frame=dict(frame_number=1,start_seconds=1,end_seconds=2)
        row=api.export_interval(self.source,frame,out,encoder='libx264');Path(row['clip_path']).write_bytes(b'broken')
        with self.assertRaises(ValueError):api.export_interval(self.source,frame,out,encoder='libx264')

    def test_mkv_copy_starts_at_selected_keyframe_not_previous_gop(self):
        api=importlib.import_module('media');source=self.root/'source.mkv'
        subprocess.run(['ffmpeg','-v','error','-i',str(self.source),'-c','copy',str(source)],check=True)
        result=api.export_interval(source,dict(frame_number=1,start_seconds=2.,end_seconds=3.5),self.root/'mkv-copy')
        def first_hash(path,seek):
            raw=subprocess.check_output(['ffmpeg','-v','error','-ss',str(seek),'-i',str(path),'-an','-frames:v','1','-vf','format=yuv420p','-f','framemd5','-'],text=True)
            return [l.rsplit(',',1)[-1].strip() for l in raw.splitlines() if not l.startswith('#')][-1]
        self.assertEqual(first_hash(source,result['actual_start_seconds']),first_hash(result['clip_path'],0))

    def test_mkv_first_key_with_missing_dts_can_copy_from_source_start(self):
        api=importlib.import_module('media');source=self.root/'offset.mkv'
        subprocess.run(['ffmpeg','-v','error','-copyts','-itsoffset','0.023','-i',str(self.source),'-c','copy','-avoid_negative_ts','disabled',str(source)],check=True)
        self.assertGreater(api.keyframe_index(source)[0]['pts'],0)
        result=api.export_interval(source,dict(frame_number=1,start_seconds=0.,end_seconds=2.),self.root/'first')
        self.assertEqual(result['identity']['seek'],0)
        self.assertEqual(result['first_decoded_frame_md5'],result['source_reference_frame_md5'])

    def test_tail_coverage_uses_max_packet_pts_not_stream_duration(self):
        api=importlib.import_module('media');frame=dict(frame_number=1,start_seconds=1.,end_seconds=3.)
        result=api.export_interval(self.source,frame,self.root/'tail')
        expected=result['actual_start_seconds']+api.video_packet_end(result['clip_path'])-result['output_video_first_pts']
        self.assertAlmostEqual(result['encoded_source_end_seconds'],expected,places=6)

    def test_positive_format_start_uses_absolute_source_pts_for_reference(self):
        api=importlib.import_module('media');base=self.root/'twentyfive.mp4';source=self.root/'offset80.mkv'
        subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=s=160x90:r=25:d=4','-c:v','libx264','-g','50',str(base)],check=True)
        subprocess.run(['ffmpeg','-v','error','-copyts','-itsoffset','0.08','-i',str(base),'-c','copy','-avoid_negative_ts','disabled',str(source)],check=True)
        result=api.export_interval(source,dict(frame_number=1,start_seconds=0,end_seconds=2),self.root/'abs-start')
        self.assertEqual(result['first_decoded_frame_md5'],result['source_reference_frame_md5'])


if __name__=='__main__':unittest.main()
