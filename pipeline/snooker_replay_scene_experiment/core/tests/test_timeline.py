"""Partitions must not lose frames or propagate a replay parity error."""
import importlib
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def implementation():
    try:
        return importlib.import_module('timeline')
    except ModuleNotFoundError as error:
        raise AssertionError('source-first timeline implementation is missing') from error


class TimelineTests(unittest.TestCase):
    def test_hits_across_chunk_boundary_merge_into_one_animation(self):
        events = implementation().make_events([
            {'frame': 14999, 'mse': .0003}, {'frame': 15000, 'mse': .0001},
            {'frame': 15001, 'mse': .0002}], 16000, 25)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]['peak_frame'], 15000)
        self.assertEqual(events[0]['matching_frames'], [14999, 15000, 15001])

    def test_guard_contains_small_tail_beyond_old_red_cutoff(self):
        e = implementation().make_events([{'frame': 443, 'mse': .0001}], 629, 25)[0]
        self.assertEqual((e['start_frame'], e['end_frame']), (430, 469))
        self.assertLess(466, e['end_frame'])

    def test_unique_pair_forms_complete_partition(self):
        api = implementation()
        events = api.make_events([{'frame': f, 'mse': .0001} for f in [100, 200]], 500, 25)
        parts = api.partition_timeline(events, 500, 25)
        self.assertEqual([(x['kind'], x['start_frame'], x['end_frame']) for x in parts],
                         [('normal', 0, 87), ('replay', 87, 226), ('normal', 226, 500)])

    def test_empty_hits_mean_one_normal_region(self):
        parts = implementation().partition_timeline([], 50, 25)
        self.assertEqual([(x['kind'], x['start_frame'], x['end_frame']) for x in parts], [('normal', 0, 50)])

    def test_ambiguous_chains_never_force_pairing(self):
        api = implementation()
        for frames in [[100, 200, 300], [100, 200, 300, 400]]:
            events = api.make_events([{'frame': f, 'mse': .0001} for f in frames], 2000, 25)
            parts = api.partition_timeline(events, 2000, 25)
            self.assertFalse(any(p['kind'] == 'replay' for p in parts))
            self.assertTrue(any(p['kind'] == 'uncertain' for p in parts))
            self.assertEqual(sum(p['end_frame']-p['start_frame'] for p in parts), 2000)

    def test_orphan_does_not_flip_later_independent_pair(self):
        api = implementation()
        events = api.make_events([{'frame': f, 'mse': .0001} for f in [100, 3000, 3100]], 4000, 25)
        parts = api.partition_timeline(events, 4000, 25)
        replay = [p for p in parts if p['kind'] == 'replay']
        self.assertEqual([(p['start_frame'], p['end_frame']) for p in replay], [(2987, 3126)])
        self.assertEqual(parts[0]['kind'], 'uncertain')
        self.assertEqual(parts[-1]['kind'], 'normal')

    def test_overlapping_uncertainty_does_not_create_frame_gaps(self):
        api = implementation()
        events = api.make_events([{'frame': f, 'mse': .0001} for f in [100, 1300, 1400]], 2500, 25)
        parts = api.partition_timeline(events, 2500, 25)
        for left, right in zip(parts, parts[1:]):
            self.assertEqual(left['end_frame'], right['start_frame'])
        self.assertEqual(parts[0]['start_frame'], 0)
        self.assertEqual(parts[-1]['end_frame'], 2500)

    def test_source_edges_never_create_negative_or_empty_segments(self):
        api = implementation()
        events = api.make_events([{'frame': f, 'mse': .0001} for f in [0, 90]], 100, 25)
        parts = api.partition_timeline(events, 100, 25)
        self.assertTrue(all(0 <= p['start_frame'] < p['end_frame'] <= 100 for p in parts))
        self.assertEqual(sum(p['end_frame']-p['start_frame'] for p in parts), 100)

    def test_real_pts_use_terminal_for_last_frame(self):
        fn = implementation().frame_bounds_to_pts
        pts = [10., 10.04, 10.12, 10.16]
        self.assertEqual(fn(1, 3, pts, 10.2), (10.04, 10.16))
        self.assertEqual(fn(3, 4, pts, 10.2), (10.16, 10.2))

    def test_invalid_hits_and_frame_counts_are_rejected(self):
        api = implementation()
        for hits, n, fps in [([{'frame': -1, 'mse': 0}], 10, 25),
                             ([{'frame': 10, 'mse': 0}], 10, 25),
                             ([], 0, 25), ([], 10, float('nan'))]:
            with self.subTest(hits=hits, n=n, fps=fps), self.assertRaises(ValueError):
                api.make_events(hits, n, fps)

    def test_bad_pair_limits_and_pts_are_rejected(self):
        api = implementation()
        with self.assertRaises(ValueError):
            api.partition_timeline([], 100, 25, min_pair_seconds=10, max_pair_seconds=2)
        for args in [(0, 0, [0., .04], .08), (0, 3, [0., .04], .08), (0, 2, [0., 0.], .08)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                api.frame_bounds_to_pts(*args)


class SequentialPairTests(unittest.TestCase):
    def events(self, frames, n=3000):
        return implementation().make_events([{'frame':f,'mse':.0001} for f in frames],n,25.)

    def check_coverage(self,plan,n):
        parts=plan['intervals']
        self.assertEqual(parts[0]['start_frame'],0);self.assertEqual(parts[-1]['end_frame'],n)
        self.assertTrue(all(p['end_frame']>p['start_frame'] for p in parts))
        self.assertTrue(all(a['end_frame']==b['start_frame'] for a,b in zip(parts,parts[1:])))
        self.assertEqual(sum(p['end_frame']-p['start_frame'] for p in parts),n)

    def test_four_event_chain_becomes_two_fixed_pairs_not_one_uncertain_block(self):
        plan=implementation().sequential_pair_plan(self.events([100,200,900,1000]),3000,25.)
        self.assertEqual([p['event_ids'] for p in plan['pairs']],[[1,2],[3,4]])
        self.assertEqual([(p['start_frame'],p['end_frame']) for p in plan['pairs']],[(87,226),(887,1026)])
        self.assertTrue(plan['ready']);self.check_coverage(plan,3000)

    def test_six_event_chain_still_yields_three_replays_in_time_order(self):
        events=self.events([100,200,600,800,1200,1400])
        plan=implementation().sequential_pair_plan(list(reversed(events)),3000,25.)
        self.assertEqual([p['event_ids'] for p in plan['pairs']],[[1,2],[3,4],[5,6]])
        self.assertEqual(sum(p['kind']=='replay' for p in plan['intervals']),3)
        self.check_coverage(plan,3000)

    def test_long_pair_is_flagged_without_sliding_later_pair_indices(self):
        plan=implementation().sequential_pair_plan(self.events([100,1600,2000,2100]),3000,25.)
        self.assertEqual([(p['event_ids'],p['accepted']) for p in plan['pairs']],
                         [([1,2],False),([3,4],True)])
        self.assertEqual(plan['pairs'][0]['reason'],'duration_out_of_bounds')
        self.assertFalse(plan['ready']);self.check_coverage(plan,3000)

    def test_odd_event_count_does_not_assume_phase_for_the_whole_file(self):
        plan=implementation().sequential_pair_plan(self.events([100,200,900]),3000,25.)
        self.assertFalse(plan['ready']);self.assertEqual(plan['pairs'],[])
        self.assertEqual([(p['kind'],p['start_frame'],p['end_frame']) for p in plan['intervals']],
                         [('uncertain',0,3000)])

    def test_max_duration_applies_to_whole_output_clip_including_guards(self):
        events=[{'event_id':1,'start_frame':0,'peak_frame':13,'end_frame':40},
                {'event_id':2,'start_frame':1086,'peak_frame':1099,'end_frame':1125}]
        plan=implementation().sequential_pair_plan(events,1200,25.,max_replay_seconds=45.)
        self.assertTrue(plan['pairs'][0]['accepted']);self.assertEqual(plan['pairs'][0]['duration_seconds'],45.)
        events[1]['end_frame']=1126
        plan=implementation().sequential_pair_plan(events,1200,25.,max_replay_seconds=45.)
        self.assertFalse(plan['pairs'][0]['accepted'])

    def test_too_short_pair_and_overlapping_guards_are_not_force_labeled(self):
        fn=implementation().sequential_pair_plan
        short=fn(self.events([100,106]),3000,25.)
        self.assertFalse(short['pairs'][0]['accepted'])
        overlap=fn(self.events([100,200,230,330]),3000,25.)
        self.assertEqual([p['accepted'] for p in overlap['pairs']],[False,False])
        self.assertEqual([p['reason'] for p in overlap['pairs']],['overlapping_guards','overlapping_guards'])
        self.check_coverage(overlap,3000)

    def test_one_pair_cannot_overlap_its_own_transition_windows(self):
        plan=implementation().sequential_pair_plan(self.events([100,113]),3000,25.)
        self.assertFalse(plan['pairs'][0]['accepted'])
        self.assertEqual(plan['pairs'][0]['reason'],'overlapping_transition_guards')
        self.assertFalse(any(p['kind']=='replay' for p in plan['intervals']))
        self.check_coverage(plan,3000)

    def test_empty_scan_and_invalid_bounds_are_explicit(self):
        fn=implementation().sequential_pair_plan
        plan=fn([],100,25.)
        self.assertTrue(plan['ready']);self.assertEqual(plan['pairs'],[]);self.check_coverage(plan,100)
        for args in [(0,25.,2.,45.),(100,float('nan'),2.,45.),(100,25.,10.,2.)]:
            with self.assertRaises(ValueError):fn([],args[0],args[1],args[2],args[3])

    def test_duplicate_event_identity_and_source_bounds_are_rejected(self):
        fn=implementation().sequential_pair_plan
        events=self.events([100,200]);events[1]['event_id']=1
        with self.assertRaises(ValueError):fn(events,3000,25.)
        events=self.events([100,200]);events[0]['start_frame']=-1
        with self.assertRaises(ValueError):fn(events,3000,25.)


if __name__ == '__main__':
    unittest.main()
