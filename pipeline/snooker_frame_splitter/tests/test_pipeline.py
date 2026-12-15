import importlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

class PipelineTests(unittest.TestCase):
    def test_copy_uses_safe_prior_keyframe_to_preserve_break_preroll(self):
        api=importlib.import_module('pipeline')
        frames=[dict(start_seconds=0,end_seconds=27,anchor_seconds=0),dict(start_seconds=27,end_seconds=60,anchor_seconds=32,previous_play_last_seconds=15)]
        api.snap_partition(frames,[0,10,20,25,30,35,40,50],60)
        self.assertEqual(frames[1]['actual_start_seconds'],25)
        self.assertEqual(frames[0]['actual_end_seconds'],25)
        self.assertEqual(frames[1]['copy_preroll_seconds'],2)
    def test_input_manifest_and_directory_exclude_outputs(self):
        api=importlib.import_module('pipeline')
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);a=root/'a.mp4';a.touch();out=root/'output';out.mkdir();(out/'frame.mp4').touch()
            self.assertEqual(api.input_sources([str(root)],out),[a.resolve()])
            manifest=root/'inputs.json';manifest.write_text('["a.mp4"]')
            self.assertEqual(api.input_sources([str(manifest)],out),[a.resolve()])
    def test_copy_partition_uses_identical_shared_boundaries(self):
        api=importlib.import_module('pipeline')
        frames=[dict(start_seconds=0,end_seconds=12.4),dict(start_seconds=12.4,end_seconds=20.8)]
        api.snap_partition(frames,[0,5,10,15,20],25)
        self.assertEqual(frames[0]['actual_end_seconds'],frames[1]['actual_start_seconds'])
        self.assertEqual(frames[1]['actual_start_seconds'],15)
        self.assertEqual(frames[-1]['actual_end_seconds'],20.8)

    def test_copy_boundary_never_moves_after_opening_anchor(self):
        api=importlib.import_module('pipeline')
        frames=[dict(start_seconds=0,end_seconds=12),dict(start_seconds=12,anchor_seconds=14,end_seconds=20)]
        with self.assertRaisesRegex(ValueError,'keyframe'):api.snap_partition(frames,[0,10,15],25)

    def test_no_late_copy_even_when_red_cluster_persists(self):
        api=importlib.import_module('pipeline')
        frames=[dict(start_seconds=0,end_seconds=12),dict(start_seconds=12,anchor_seconds=14,opening_evidence_end_seconds=16,end_seconds=20)]
        api.snap_partition(frames,[0,10,15],25,fallback='h264_nvenc')
        self.assertEqual(frames[1]['actual_start_seconds'],12)
        self.assertEqual(frames[1]['export_encoder'],'h264_nvenc')

    def test_first_key_can_have_small_mux_offset(self):
        api=importlib.import_module('pipeline')
        frames=[dict(start_seconds=0,anchor_seconds=0,end_seconds=5)]
        api.snap_partition(frames,[.023,1.023],6)
        self.assertEqual(frames[0]['actual_start_seconds'],.023)

    def test_copy_can_use_earlier_key_only_after_previous_live_play(self):
        api=importlib.import_module('pipeline')
        frames=[dict(start_seconds=0,end_seconds=12),dict(start_seconds=12,anchor_seconds=14,opening_evidence_end_seconds=14,previous_play_last_seconds=9,end_seconds=20)]
        api.snap_partition(frames,[0,10,15],25)
        self.assertEqual(frames[1]['actual_start_seconds'],10)
        frames[1]['previous_play_last_seconds']=10
        with self.assertRaisesRegex(ValueError,'keyframe'):api.snap_partition(frames,[0,10,15],25)
    def test_batch_failure_isolated_and_nonzero_status(self):
        api=importlib.import_module('pipeline')
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);a=root/'a.mp4';b=root/'b.mp4';a.touch();b.touch()
            def work(source,*args,**kwargs):
                if source.name==a.name:raise ValueError('unreadable profile')
                return dict(status='complete',frames=3)
            with patch.object(api,'process_video',side_effect=work):
                result=api.run_batch([a,b],root/'out',{})
            self.assertEqual([x['status'] for x in result['videos']],['failed','complete'])
            self.assertEqual(result['status'],'partial_failure')
    def test_source_identity_rejects_changed_config_before_reuse(self):
        api=importlib.import_module('pipeline')
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'run.json';api.claim_run(p,dict(source='abc',config=1),False)
            with self.assertRaisesRegex(ValueError,'resume'):api.claim_run(p,dict(source='abc',config=1),False)
            with self.assertRaisesRegex(ValueError,'identity'):api.claim_run(p,dict(source='abc',config=2),True)
            self.assertEqual(api.claim_run(p,dict(source='abc',config=1),True)['status'],'running')

    def test_custom_profile_contents_are_part_of_identity(self):
        api=importlib.import_module('pipeline')
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'profile.json';p.write_text('{"name":"a"}')
            before=api.effective_config({'profile':str(p)})
            p.write_text('{"name":"b"}')
            self.assertNotEqual(before,api.effective_config({'profile':str(p)}))

    def test_missing_manifest_member_does_not_discard_good_source(self):
        api=importlib.import_module('pipeline')
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'good.mp4').touch();m=root/'inputs.json';m.write_text('["missing.mp4","good.mp4"]')
            sources=api.input_sources([str(m)],root/'out')
            def work(source,*args,**kwargs):
                source.resolve(strict=True)
                return dict(status='complete')
            with patch.object(api,'process_video',side_effect=work):r=api.run_batch(sources,root/'out',{})
            self.assertEqual([v['status'] for v in r['videos']],['failed','complete'])

    def test_refinement_covers_both_score_change_and_rack_without_scanning_entire_game(self):
        api=importlib.import_module('pipeline')
        state=dict(first_seconds=100)
        self.assertEqual(api.refine_window(state,dict(anchor_seconds=145,boundary_reason='rack_and_zero_points'),1000),(95,157))
        self.assertEqual(api.refine_window(state,dict(anchor_seconds=100,boundary_reason='score_change'),1000),(40,200))

    def test_score_gap_is_recovered_from_real_additional_reads_not_invented(self):
        api=importlib.import_module('pipeline')
        def rows(pair,start):return [dict(seconds=start+i*5,left=pair[0],right=pair[1],best_of=19,image=f'{start}-{i}.jpg',
            points_left=50 if start==0 else 0,points_right=0,rack_score=.85 if start==40 else 0.) for i in range(6)]
        data=rows((2,5),0)+rows((3,6),90)
        with tempfile.TemporaryDirectory() as d:
            with patch.object(api,'extract_images',return_value=[]),patch.object(api,'scan_rows',return_value=rows((3,5),40)):
                _,states=api.ensure_score_continuity(Path('source.mp4'),Path(d),data,None,{}, {},dict(duration=200,width=1920),lambda **x:None,'test')
            self.assertEqual([(s['left'],s['right']) for s in states],[(2,5),(3,5),(3,6)])
            import json
            self.assertTrue(json.loads((Path(d)/'score_history_test.json').read_text())['valid'])

    def test_unresolved_score_jump_blocks_export_and_keeps_review_evidence(self):
        api=importlib.import_module('pipeline')
        data=[dict(seconds=i*5,left=2,right=5,best_of=19) for i in range(6)]+[dict(seconds=40+i*5,left=4,right=5,best_of=19) for i in range(6)]
        with tempfile.TemporaryDirectory() as d:
            with patch.object(api,'extract_images',return_value=[]),patch.object(api,'scan_rows',return_value=[]):
                with self.assertRaisesRegex(ValueError,'continuity'):
                    api.ensure_score_continuity(Path('source.mp4'),Path(d),data,None,{}, {},dict(duration=200,width=1920),lambda **x:None,'test')
            self.assertTrue((Path(d)/'continuity_review.json').is_file())

    def test_dropped_prefix_cannot_hide_missing_games(self):
        api=importlib.import_module('pipeline')
        data=[dict(seconds=i*5,left=0,right=0,best_of=19) for i in range(3)]+[dict(seconds=200+i*5,left=0,right=3,best_of=19) for i in range(20)]
        with tempfile.TemporaryDirectory() as d:
            with patch.object(api,'extract_images',return_value=[]) as extract,patch.object(api,'scan_rows',return_value=[]):
                with self.assertRaisesRegex(ValueError,'continuity'):
                    api.ensure_score_continuity(Path('source.mp4'),Path(d),data,None,{}, {},dict(duration=400,width=1920),lambda **x:None,'test')
                self.assertTrue(extract.called)

    def test_recovery_searches_full_previous_state_and_rejects_tail_only_opening(self):
        api=importlib.import_module('pipeline')
        data=[dict(seconds=i*5,left=0,right=0,best_of=19) for i in range(240)]+[dict(seconds=1200+i*5,left=0,right=2,best_of=19) for i in range(12)]
        tail=[dict(seconds=1187+i,left=0,right=1,best_of=19,points_left=40,points_right=20) for i in range(12)]
        with tempfile.TemporaryDirectory() as d:
            with patch.object(api,'extract_images',return_value=[]) as extract,patch.object(api,'scan_rows',return_value=tail):
                with self.assertRaisesRegex(ValueError,'opening boundary needs review'):
                    api.ensure_score_continuity(Path('source.mp4'),Path(d),data,None,{}, {},dict(duration=1400,width=1920),lambda **x:None,'test')
                self.assertEqual(extract.call_args.kwargs['start'],0)

    def test_equal_ocr_counts_choose_actual_counter_background_not_first_profile(self):
        from PIL import Image
        api=importlib.import_module('pipeline')
        class Engine:
            best_of=None
            def read(self,path,seconds,profile,points=False):return dict(left=12,right=13,best_of=35,image=str(path),seconds=seconds)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'frame.png';Image.new('RGB',(640,360),'#18a187').save(p)
            profile,report=api.calibration([dict(image=str(p),seconds=t) for t in (0,5,10)],Engine(),'auto',1)
            self.assertEqual(profile['name'],'wst_yellow');self.assertEqual([r['valid'] for r in report['candidates']],[3,3])
