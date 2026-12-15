"""Real media, checkpoint and source-frame tests for the overnight worker."""
import importlib
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def implementation():
    try:
        return importlib.import_module('pipeline')
    except ModuleNotFoundError as error:
        raise AssertionError('replay-first pipeline implementation is missing') from error


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg required')
class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name); self.source = self.root/'source.mp4'
        subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=320x180:rate=10:duration=4',
            '-f','lavfi','-i','sine=frequency=440:duration=4','-c:v','libx264','-pix_fmt','yuv420p',
            '-c:a','aac','-shortest',str(self.source)],check=True)
        self.template = self.root/'reference.png'
        subprocess.run(['ffmpeg','-v','error','-i',str(self.source),'-frames:v','1',str(self.template)],check=True)
        self.output = self.root/'new-run'

    def config(self):
        api = implementation()
        return api.initialize(self.source, self.output, [self.template],
                              {'encoder':'libx264','reserve_gb':0,'chunk_seconds':1,'workers':1})

    def test_real_source_pts_and_audio_are_retained(self):
        m = implementation().read_source(self.source)
        self.assertEqual(len(m['pts']), 40)
        self.assertEqual(m['fps'], 10)
        self.assertTrue(m['has_audio'])
        self.assertAlmostEqual(m['terminal'], 4.)
        self.assertEqual(m['pts'][:3], [0., .1, .2])

    def test_default_pipeline_uses_fixed_sequential_pairs_and_can_select_legacy(self):
        api=implementation();cfg=self.config()
        events=api.make_events([{'frame':f,'mse':.0001} for f in [100,200,900,1000]],3000,25.)
        plan=api.plan_intervals(events,3000,25.,cfg['settings'])
        self.assertEqual([p['event_ids'] for p in plan['intervals'] if p['kind']=='replay'],[[1,2],[3,4]])
        legacy=api.plan_intervals(events,3000,25.,dict(cfg['settings'],pairing_strategy='isolated'))
        self.assertFalse(any(p['kind']=='replay' for p in legacy['intervals']))

    def test_invalid_pairing_strategy_and_duration_are_rejected_before_config(self):
        api=implementation()
        for extra in [{'pairing_strategy':'bogus'},{'min_pair_seconds':45,'max_pair_seconds':2}]:
            with self.subTest(extra=extra),self.assertRaises(ValueError):
                api.initialize(self.source,self.output,[self.template],dict(encoder='libx264',reserve_gb=0,**extra))
        self.assertFalse((self.output/'config.json').exists())

    def test_validated_pts_not_rounded_reported_rate_controls_timing(self):
        api=implementation();metadata=api.probe_media(self.source)
        metadata['fps']=10.0009
        with patch.object(api,'probe_media',return_value=metadata):
            result=api.read_source(self.source)
        self.assertEqual(result['fps'],10.)
        self.assertEqual(result['reported_fps'],10.0009)

    def test_trailing_mp4_discard_packet_is_not_a_display_frame(self):
        api=implementation();original=api.subprocess.check_output
        packets='\n'.join(f'{i/10:.6f},{"_D" if i==39 else "__"}' for i in range(40))
        def probe(command, **kwargs):
            return packets if '-show_packets' in command else original(command, **kwargs)
        with patch.object(api.subprocess,'check_output',side_effect=probe):
            result=api.read_source(self.source)
        self.assertEqual(result['frames'],39)
        self.assertEqual(result['encoded_packet_count'],40)
        self.assertEqual(result['discarded_tail_packets'],1)
        self.assertEqual(result['pts'][-1],3.8)
        self.assertAlmostEqual(result['terminal'],3.9)

    def test_discard_packet_inside_display_timeline_is_rejected(self):
        api=implementation();original=api.subprocess.check_output
        packets='\n'.join(f'{i/10:.6f},{"_D" if i==20 else "__"}' for i in range(40))
        def probe(command, **kwargs):
            return packets if '-show_packets' in command else original(command, **kwargs)
        with patch.object(api.subprocess,'check_output',side_effect=probe):
            with self.assertRaisesRegex(ValueError,'discard.*tail'):
                api.read_source(self.source)

    def test_nonfinite_discard_packet_timestamp_is_rejected(self):
        api=implementation();original=api.subprocess.check_output
        for value in ('nan','inf'):
            packets='\n'.join(f'{i/10:.6f},__' for i in range(39))+f'\n{value},_D'
            def probe(command, **kwargs):
                return packets if '-show_packets' in command else original(command, **kwargs)
            with self.subTest(value=value),patch.object(api.subprocess,'check_output',side_effect=probe):
                with self.assertRaisesRegex(ValueError,'finite'):
                    api.read_source(self.source)

    def test_duplicate_and_gapped_pts_are_rejected(self):
        api=implementation();metadata=api.probe_media(self.source)
        for pts in ([0.,.1,.1,.3],[0.,.1,.3,.4]):
            with self.subTest(pts=pts),patch.object(api,'probe_media',return_value=metadata),\
                    patch.object(api.subprocess,'check_output',return_value='\n'.join(map(str,pts))):
                with self.assertRaises(ValueError):api.read_source(self.source)

    def test_nonzero_scan_chunks_use_source_pts_and_exact_frame_identity(self):
        import numpy as np
        api=implementation();cfg=self.config()
        raw=subprocess.check_output(api.sampling_command(self.source,count=40))
        frames=np.frombuffer(raw,np.uint8).reshape(40,90,160,3)
        for start in (17,33):
            with self.subTest(start=start):
                template=frames[start:start+1].astype(np.float32)/255.
                chunk={'index':start,'start_frame':start,'end_frame':start+3,'start_seconds':start/10.}
                with patch.object(api,'scan_chunk',wraps=api.scan_chunk) as wrapped:
                    scan=api.cached_scan(self.source,self.output,chunk,10.0009,template,cfg)
                self.assertEqual(wrapped.call_args.kwargs['start_seconds'],start/10.)
                self.assertEqual(scan['best_frame'],start)
                self.assertLess(scan['minimum_mse'],1e-9)

    def test_encoder_stops_when_space_drops_during_encoding(self):
        api=implementation()
        with patch.object(api,'require_space',side_effect=[10**12,OSError('reserve reached')]),\
                patch.object(api.time,'sleep'):
            with self.assertRaisesRegex(OSError,'reserve reached'):
                api.run_guarded_encoder([sys.executable,'-c','import time; time.sleep(30)'],
                                        self.root,1024,poll_seconds=.01,headroom_bytes=512)

    def test_sampling_detects_the_exact_reference_frame(self):
        api=implementation(); t=api.load_templates([self.template])
        scan=api.scan_chunk(self.source, 0, 10, 10., t, .001)
        self.assertEqual(scan['decoded_frames'],10)
        self.assertTrue(any(h['frame']==0 and h['mse']<.00001 for h in scan['hits']))

    def test_event_evidence_covers_both_guard_edges_and_peak(self):
        api=implementation();cfg=self.config();m=api.read_source(self.source)
        event={'event_id':1,'start_frame':5,'peak_frame':10,'end_frame':21}
        result=api.write_event_evidence(self.source,[event],m,self.output,cfg)
        self.assertEqual(result[0]['source_frames'],[4,10,21])
        self.assertEqual(len(result[0]['images']),3)
        self.assertTrue(all(Path(p).is_file() for p in result[0]['images']))

    def test_entire_run_partitions_all_frames_and_can_resume(self):
        api=implementation()
        options={'encoder':'libx264','reserve_gb':0,'chunk_seconds':1,'workers':1}
        summary=api.run(self.source,self.output,[self.template],options)
        self.assertEqual(summary['status'],'complete')
        self.assertEqual(summary['frames'],40)
        self.assertEqual(summary['preserved_output_frames'],40)
        rows=json.loads((self.output/'manifest.json').read_text())
        self.assertEqual(rows[0]['source_start_frame'],0)
        self.assertEqual(rows[-1]['source_end_frame_exclusive'],40)
        self.assertTrue(all(not r['label'] for r in rows if r['kind']!='replay'))
        before={p.name:p.stat().st_mtime_ns for p in (self.output/'receipts').glob('*.json')}
        again=api.run(self.source,self.output,[self.template],options)
        self.assertEqual(again['preserved_output_frames'],40)
        self.assertEqual({p.name:p.stat().st_mtime_ns for p in (self.output/'receipts').glob('*.json')},before)

    def test_changed_input_template_or_config_cannot_reuse_run(self):
        cfg=self.config(); self.assertEqual(self.config()['identity'],cfg['identity'])
        with self.assertRaises(ValueError):
            implementation().initialize(self.source,self.output,[self.template],
                {'encoder':'libx264','reserve_gb':0,'chunk_seconds':2,'workers':1})
        self.template.write_bytes(self.template.read_bytes()+b'changed')
        with self.assertRaises(ValueError): self.config()

    def test_scanner_resume_keeps_existing_verified_checkpoint(self):
        api=implementation();cfg=self.config();t=api.load_templates([self.template])
        chunk={'index':0,'start_frame':0,'end_frame':10}
        first=api.cached_scan(self.source,self.output,chunk,10.,t,cfg)
        p=self.output/'scan'/'chunk-00000.json'; original=p.read_bytes(); stamp=p.stat().st_mtime_ns
        second=api.cached_scan(self.source,self.output,chunk,10.,t,cfg)
        self.assertEqual(second['hits'],first['hits'])
        self.assertTrue(second['reused'])
        self.assertEqual(p.stat().st_mtime_ns,stamp);self.assertEqual(p.read_bytes(),original)
        data=json.loads(original);data['decoded_frames']=9;p.write_text(json.dumps(data))
        with self.assertRaises(ValueError): api.cached_scan(self.source,self.output,chunk,10.,t,cfg)

    def test_render_is_frame_exact_preserves_audio_and_resumes(self):
        api=implementation();cfg=self.config();m=api.read_source(self.source)
        segment={'segment_id':'segment-000001','kind':'normal','start_frame':7,'end_frame':23,
                 'source_start_seconds':.7,'source_end_seconds':2.3}
        before=api.digest(self.source)
        result=api.render_segment(self.source,segment,m,self.output,cfg)
        actual=api.probe_media(Path(result['clip_path']),count_frames=True)
        self.assertEqual(actual['frames'],16);self.assertTrue(actual['has_audio'])
        import cv2
        import numpy as np
        original=cv2.VideoCapture(str(self.source));rendered=cv2.VideoCapture(result['clip_path'])
        try:
            for source_index,clip_index in ((7,0),(22,15)):
                original.set(cv2.CAP_PROP_POS_FRAMES,source_index);ok,a=original.read()
                rendered.set(cv2.CAP_PROP_POS_FRAMES,clip_index);ok2,b=rendered.read()
                self.assertTrue(ok and ok2)
                self.assertLess(float(np.abs(a.astype(float)-b.astype(float)).mean()),3.)
        finally:original.release();rendered.release()
        self.assertEqual(api.digest(self.source),before)
        stamp=Path(result['clip_path']).stat().st_mtime_ns
        self.assertTrue(api.render_segment(self.source,segment,m,self.output,cfg)['reused'])
        self.assertEqual(Path(result['clip_path']).stat().st_mtime_ns,stamp)

    def test_corrupt_completed_output_is_refused_not_overwritten(self):
        api=implementation();cfg=self.config();m=api.read_source(self.source)
        segment={'segment_id':'segment-000001','kind':'replay','start_frame':0,'end_frame':10,
                 'source_start_seconds':0.,'source_end_seconds':1.}
        result=api.render_segment(self.source,segment,m,self.output,cfg)
        path=Path(result['clip_path']);path.write_bytes(b'corrupt output')
        with self.assertRaises(ValueError):api.render_segment(self.source,segment,m,self.output,cfg)
        self.assertEqual(path.read_bytes(),b'corrupt output')

    def test_low_disk_or_output_containing_source_are_rejected(self):
        api=implementation()
        with self.assertRaises(OSError):api.require_space(self.root,shutil.disk_usage(self.root).free+1)
        with self.assertRaises(ValueError):api.initialize(self.source,self.root,[self.template],{'reserve_gb':0})

    def test_rejected_resume_does_not_replace_a_finished_status(self):
        self.config();status=self.output/'status.json'
        original=b'{"phase":"complete","pid":-1}\n';status.write_bytes(original)
        script=Path(__file__).resolve().parents[1]/'pipeline.py'
        result=subprocess.run([sys.executable,str(script),'--source',str(self.source),
            '--output',str(self.output),'--template',str(self.template),'--encoder','libx264',
            '--reserve-gb','0','--workers','1','--chunk-seconds','2'],capture_output=True,text=True)
        self.assertNotEqual(result.returncode,0)
        self.assertEqual(status.read_bytes(),original)
        self.assertFalse((self.output/'failure.json').exists())

    def test_rejected_output_does_not_create_a_lock_beside_source(self):
        with self.assertRaises(ValueError):
            implementation().run(self.source,self.root,[self.template],{'reserve_gb':0})
        self.assertFalse((self.root/'run.lock').exists())

    def test_last_video_segment_retains_audio_tail(self):
        api=implementation();cfg=self.config();source=self.root/'long-audio.mp4'
        subprocess.run(['ffmpeg','-v','error','-i',str(self.source),'-f','lavfi','-i',
            'sine=frequency=440:duration=5','-map','0:v:0','-map','1:a:0',
            '-c:v','copy','-c:a','aac',str(source)],check=True)
        m=api.read_source(source)
        segment={'segment_id':'segment-000002','kind':'normal','start_frame':30,'end_frame':40,
                 'source_start_seconds':3.,'source_end_seconds':4.}
        result=api.render_segment(source,segment,m,self.output,cfg)
        actual=api.probe_media(Path(result['clip_path']),count_frames=True)
        self.assertEqual(actual['frames'],10)
        self.assertGreater(actual['duration'],1.9)

    @unittest.skipUnless(importlib.util.find_spec('scenedetect'), 'PySceneDetect required; run where it is installed')
    def test_detector_uses_verified_pts_rate_despite_container_rounding(self):
        from scenedetect import open_video
        api=implementation()
        def rounded_container(path, frame_rate=None, **kwargs):
            return open_video(path,frame_rate=frame_rate if frame_rate is not None else 10.0009,**kwargs)
        with patch('scenedetect.open_video',side_effect=rounded_container):
            parts=api.detect_normal_interval(self.source,{'kind':'normal','start_frame':5,'end_frame':35},10.)
        self.assertEqual(parts[0]['start_frame'],5)
        self.assertEqual(parts[-1]['end_frame'],35)

    @unittest.skipUnless(importlib.util.find_spec('scenedetect'), 'PySceneDetect required; run where it is installed')
    def test_detector_reports_absolute_bounds_and_never_splits_replay(self):
        api=implementation()
        source=self.root/'colors.mp4'
        subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','color=c=black:s=160x90:r=10:d=2',
            '-f','lavfi','-i','color=c=white:s=160x90:r=10:d=2','-filter_complex',
            '[0:v][1:v]concat=n=2:v=1:a=0[v]','-map','[v]','-c:v','libx264',str(source)],check=True)
        parts=api.detect_normal_interval(source,{'kind':'normal','start_frame':5,'end_frame':35},10.,
                                         min_scene_seconds=.5,downscale=1)
        self.assertEqual([(p['start_frame'],p['end_frame']) for p in parts],[(5,20),(20,35)])
        cfg=self.config(); m=api.read_source(self.source)
        intervals=[{'kind':'normal','start_frame':0,'end_frame':10},
                   {'kind':'replay','start_frame':10,'end_frame':30},
                   {'kind':'normal','start_frame':30,'end_frame':40}]
        result=api.detect_regions(self.source,intervals,m,self.output,cfg)
        self.assertEqual([(p['kind'],p['start_frame'],p['end_frame']) for p in result],
                         [('normal',0,10),('replay',10,30),('normal',30,40)])
        self.assertEqual(len(list((self.output/'normal_detection').glob('region-*.json'))),2)


if __name__=='__main__':unittest.main()
