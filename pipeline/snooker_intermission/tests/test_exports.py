import sys,tempfile,unittest,subprocess,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'snooker_frame_splitter'))
from process import export_segments
import media

class StandaloneReleaseTests(unittest.TestCase):
    def test_export_uses_precomputed_index_without_rescanning_long_source(self):
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);clip=root/'clip.mp4';clip.write_bytes(b'existing');thumb=root/'thumb.jpg';thumb.write_bytes(b'jpg')
            api=Mock();api.keyframe_index.side_effect=AssertionError('unexpected second full-source scan')
            original=dict(clip_path=str(clip),thumbnail_path=str(thumb))
            result=export_segments(root/'source',[dict(frame_number=1,start_seconds=0,end_seconds=10)],[],[original],set(),root/'new',api,root,'sha',key_index=[dict(pts=0,dts=0)])
            self.assertTrue(result[0]['reused_original']);self.assertEqual(result[0]['receipt'],original);api.keyframe_index.assert_not_called()
    def test_frozen_post_release_does_not_require_a_sibling_batch_package(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);release=root/'separate'/'post';release.mkdir(parents=True)
            for name in ('process.py','pause_rules.py'):shutil.copy2(Path(__file__).resolve().parents[1]/name,release/name)
            code="""import sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,sys.argv[1])
from process import export_segments
root=Path(sys.argv[2]);clips=root/'out/games/clips';clips.mkdir(parents=True)
(clips/'frame-0001.partial.mp4').write_bytes(b'orphan')
(clips/'frame-0002.mp4').write_bytes(b'keep');(clips/'frame-0002.json').write_text('{}')
api=SimpleNamespace(keyframe_index=lambda p:[dict(pts=0,dts=0)],export_interval=lambda *a,**k:dict(clip_path='new.mp4',thumbnail_path='new.jpg'))
export_segments(root/'source',[dict(frame_number=1,start_seconds=0,end_seconds=1,actual_start_seconds=0,actual_end_seconds=1)],[],[],{0},root/'out',api,root,'sha')
assert not (clips/'frame-0001.partial.mp4').exists()
assert (clips/'frame-0002.mp4').read_bytes()==b'keep'
assert len(list((root/'out/games/recovery').glob('*/frame-0001.partial.mp4')))==1
"""
            result=subprocess.run([sys.executable,'-I','-c',code,str(release),str(root)],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)

@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg required')
class ExportTests(unittest.TestCase):
    def test_game_pause_game_partition_has_audio_time_mapping_and_reuses_receipts(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t).resolve();source=root/'source.mp4'
            subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=160x90:rate=25','-f','lavfi','-i','anullsrc=r=48000:cl=stereo','-t','6','-c:v','libx264','-threads','1','-g','5','-keyint_min','5','-sc_threshold','0','-c:a','aac',str(source)],check=True)
            sha=media.digest(source);old=[]
            for i,(a,b) in enumerate(((0,3),(3,6)),1):old.append(media.export_interval(source,dict(frame_number=i,start_seconds=a,end_seconds=b,actual_start_seconds=a,actual_end_seconds=b),root/'old',source_sha=sha))
            frames=[dict(frame_number=1,start_seconds=0,end_seconds=1.4,actual_start_seconds=0,actual_end_seconds=1.4),dict(frame_number=2,start_seconds=2.4,end_seconds=6,actual_start_seconds=2.4,actual_end_seconds=6)]
            segments=export_segments(source,frames,[dict(start_seconds=1.4,end_seconds=2.4)],old,{0,1},root/'new',media,root,sha,export_breaks=True)
            self.assertEqual([(s['kind'],s['start_seconds'],s['end_seconds']) for s in segments],[('game',0,1.4),('game',2.4,6),('intermission',1.4,2.4)])
            self.assertTrue(all(s['receipt']['media']['has_audio'] for s in segments));self.assertTrue(all(s['receipt']['first_decoded_frame_md5']==s['receipt']['source_reference_frame_md5'] for s in segments))
            # Container duration includes AAC padding and version-dependent B-frame tails.
            # Prove the mapped video spans partition the source; bound each recorded GOP tail.
            mapped=0.
            for s in segments:
                r=s['receipt'];self.assertLessEqual(r['packet_tail_overshoot_seconds'],.24)
                self.assertAlmostEqual(r['encoded_source_end_seconds'],s['start_seconds']+media.video_packet_end(r['clip_path'])-r['output_video_first_pts'],places=6)
                mapped+=r['encoded_source_end_seconds']-s['start_seconds']-r['packet_tail_overshoot_seconds']
            self.assertAlmostEqual(mapped,6,delta=.12)
            again=export_segments(source,frames,[dict(start_seconds=1.4,end_seconds=2.4)],old,{0,1},root/'new',media,root,sha,export_breaks=True)
            self.assertTrue(all(s['receipt']['reused'] for s in again));self.assertEqual(media.digest(source),sha)

    def test_default_keeps_pause_timestamps_without_writing_pause_video(self):
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);clip=root/'original.mp4';clip.touch();thumb=root/'original.jpg';thumb.touch()
            fake=Mock();fake.keyframe_index.return_value=[]
            frames=[dict(frame_number=1,start_seconds=0,end_seconds=10)]
            originals=[dict(clip_path=str(clip),thumbnail_path=str(thumb))]
            result=export_segments(clip,frames,[dict(start_seconds=10,end_seconds=100)],originals,set(),root/'new',fake,root,'sha')
            fake.export_interval.assert_not_called();pause=result[-1]
            self.assertEqual((pause['start_seconds'],pause['end_seconds']),(10,100));self.assertTrue(pause['timestamps_only']);self.assertIsNone(pause['clip_path'])
