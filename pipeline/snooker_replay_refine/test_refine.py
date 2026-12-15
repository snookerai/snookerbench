import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


def implementation():
    try:
        return importlib.import_module('refine')
    except ModuleNotFoundError as error:
        raise AssertionError('Replay refinement implementation is missing') from error


def event(peak, start=None, end=None):
    return dict(peak_frame=peak, start_frame=peak if start is None else start,
                end_frame=peak + 1 if end is None else end, reliable=True)


class PlannerTests(unittest.TestCase):
    def test_adjacent_template_hits_are_one_event_not_one_cut_per_frame(self):
        groups = implementation().group_hits([5, 6, 7, 100, 101], max_gap=2)
        self.assertEqual(groups, [[5, 6, 7], [100, 101]])

    def test_edge_only_hits_do_not_trigger_a_split(self):
        r = implementation().plan_segments(300, 25, [event(24), event(275)])
        self.assertEqual(r['status'], 'unchanged')
        self.assertEqual(r['segments'], [])

    def test_single_internal_event_remains_pending(self):
        r = implementation().plan_segments(300, 25, [event(120, 114, 132)])
        self.assertEqual(r['status'], 'needs_confirmation')
        self.assertEqual(r['segments'], [])

    def test_single_event_can_be_explicitly_resolved_as_ab(self):
        r = implementation().plan_segments(300, 25, [event(120, 114, 132)], single_role='enter')
        self.assertEqual([(s['suffix'], s['start_frame'], s['end_frame'], s['replay']) for s in r['segments']],
                         [('a', 0, 114, False), ('b', 114, 300, True)])

    def test_single_event_can_be_explicitly_resolved_as_bc(self):
        r = implementation().plan_segments(300, 25, [event(120, 114, 132)], single_role='exit')
        self.assertEqual([(s['suffix'], s['start_frame'], s['end_frame'], s['replay']) for s in r['segments']],
                         [('b', 0, 132, True), ('c', 132, 300, False)])

    def test_abc_keeps_both_animation_spans_in_the_replay_child(self):
        r = implementation().plan_segments(839, 25, [event(367, 359, 383), event(558, 550, 575)])
        self.assertEqual(r['status'], 'ready')
        self.assertEqual([(s['suffix'], s['start_frame'], s['end_frame'], s['replay']) for s in r['segments']],
                         [('a', 0, 359, False), ('b', 359, 575, True), ('c', 575, 839, False)])
        self.assertEqual(sum(s['end_frame']-s['start_frame'] for s in r['segments']), 839)

    def test_one_internal_and_one_edge_event_still_require_confirmation(self):
        self.assertEqual(implementation().plan_segments(300, 25, [event(5), event(150)])['status'], 'needs_confirmation')

    def test_extra_events_or_overlaps_or_uncertain_spans_are_not_forced_to_abc(self):
        for events in ([event(70), event(150), event(230)],
                       [event(90, 60, 130), event(120, 100, 140)],
                       [dict(event(70), reliable=False), event(150)]):
            with self.subTest(events=events):
                r = implementation().plan_segments(300, 25, events)
                self.assertEqual((r['status'], r['segments']), ('needs_confirmation', []))

    def test_invalid_frame_ranges_and_nonfinite_rates_are_rejected(self):
        for n, fps, events in ((0,25,[]),(300,0,[]),(300,float('nan'),[]),
                               (300,25,[event(-1)]),(300,25,[event(301)]),
                               (300,25,[event(90,100,80)])):
            with self.subTest(n=n,fps=fps,events=events), self.assertRaises(ValueError):
                implementation().plan_segments(n,fps,events)

    def test_red_graphic_span_uses_local_background_and_includes_padding(self):
        scores = [0.02]*10 + [0.2,0.5,0.6,0.3,0.1] + [0.02]*15
        e = implementation().expand_event([12], scores, 10, padding=2)
        self.assertTrue(e['reliable'])
        self.assertEqual((e['start_frame'],e['end_frame']), (8,17))


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'requires existing FFmpeg')
class RendererTests(unittest.TestCase):
    def test_rendering_accepts_legacy_ffmpeg_without_fps_mode(self):
        """Reproduces the older installed FFmpeg rejecting the newer -fps_mode option."""
        api=implementation();ffmpeg=shutil.which('ffmpeg')
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=root/'scene-0479.mp4'
            subprocess.run([ffmpeg,'-v','error','-f','lavfi','-i','testsrc2=size=160x90:rate=10:duration=5',
                            '-c:v','libx264','-pix_fmt','yuv420p',str(source)],check=True)
            wrapper=root/'ffmpeg'
            wrapper.write_text(f'#!{sys.executable}\nimport os,sys\n'
                               'if "-fps_mode" in sys.argv: raise SystemExit(64)\n'
                               f'os.execv({ffmpeg!r},[{ffmpeg!r}]+sys.argv[1:])\n')
            wrapper.chmod(0o755)
            with patch.dict(os.environ,{'PATH':str(root)+os.pathsep+os.environ['PATH']}):
                bundle=api.render_bundle(source,'scene-0479',
                    api.plan_segments(50,10,[event(15,10,18),event(35,30,38)]),root/'output')
            self.assertEqual(sum(s['frame_count'] for s in bundle['segments']),50)

    def test_actual_encoded_children_cover_all_frames_and_preserve_source_and_audio(self):
        api = implementation()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=root/'scene-0479.mp4'
            subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=160x90:rate=10:duration=10',
                            '-f','lavfi','-i','sine=frequency=440:sample_rate=44100:duration=10',
                            '-c:v','libx264','-pix_fmt','yuv420p','-c:a','aac','-shortest',str(source)],check=True)
            before=hashlib.sha256(source.read_bytes()).hexdigest()
            plan=api.plan_segments(100,10,[event(25,20,30),event(70,65,75)])
            bundle=api.render_bundle(source,'scene-0479',plan,root/'output')
            self.assertEqual([s['scene'] for s in bundle['segments']], ['scene-0479-a','scene-0479-b','scene-0479-c'])
            self.assertEqual([api.probe_video(Path(s['clip_path']))['frame_count'] for s in bundle['segments']], [20,55,25])
            self.assertTrue(all(api.probe_video(Path(s['clip_path']))['has_audio'] for s in bundle['segments']))
            self.assertTrue(all(Path(s['thumbnail_path']).is_file() for s in bundle['segments']))
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),before)
            self.assertEqual(json.loads((root/'output/refinement.json').read_text())['source_sha256'],before)
            with self.assertRaises((FileExistsError,ValueError)):
                api.render_bundle(source,'scene-0479',plan,root/'output')


if __name__ == '__main__':
    unittest.main()
