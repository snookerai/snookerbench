import importlib
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def reads(pair,start,count=5,**extra):
    return [dict(seconds=start+i*5,left=pair[0],right=pair[1],best_of=19,confidence=90,
                 points_left=None,points_right=None,rack_score=0.,image='proof.jpg',**extra) for i in range(count)]


class TimelineTests(unittest.TestCase):
    def api(self):return importlib.import_module('timeline')

    def test_replay_and_short_future_misread_do_not_split(self):
        data=reads((6,3),0,10)+reads((7,3),50,3)+reads((6,3),65,20)+reads((5,3),165,4)+reads((6,3),185,10)+reads((7,3),240,12)
        states=self.api().stable_states(data)
        self.assertEqual([(s['left'],s['right']) for s in states],[(6,3),(7,3)])
        self.assertEqual(states[1]['first_seconds'],240)

    def test_old_intro_can_be_discarded_in_favor_of_full_monotonic_match(self):
        data=reads((4,0),0,4)+reads((0,0),20,20)+reads((1,0),120,20)+reads((1,1),220,20)
        self.assertEqual([(s['left'],s['right']) for s in self.api().stable_states(data)],[(0,0),(1,0),(1,1)])

    def test_hidden_scoreboard_is_unknown_and_never_zero(self):
        data=reads((6,3),0,6)+[dict(seconds=40,left=None,right=None)]+reads((6,3),45,6)
        self.assertEqual(len(self.api().stable_states(data)),1)

    def test_terminal_state_does_not_create_phantom_next_frame(self):
        data=reads((9,3),0,10)+reads((10,3),50,10)
        states=self.api().stable_states(data)
        self.assertTrue(states[-1]['terminal'])
        plan=self.api().plan_frames(data,states,duration=100,preroll=3)
        self.assertEqual(len(plan['frames']),1)
        self.assertEqual(plan['frames'][0]['frame_number'],13)

    def test_rack_and_zero_points_refine_start_and_rerack_is_not_extra_frame(self):
        data=reads((6,3),0,10)+reads((7,3),50,15)
        for row in data:
            if row['seconds'] in (70,75,80):row.update(points_left=0,points_right=0,rack_score=.9)
            if row['seconds'] in (100,105,110):row.update(points_left=0,points_right=0,rack_score=.9)
        plan=self.api().plan_frames(data,self.api().stable_states(data),duration=150,preroll=3)
        self.assertEqual(len(plan['frames']),2)
        self.assertEqual(plan['frames'][1]['start_seconds'],67)
        self.assertEqual(plan['frames'][1]['boundary_reason'],'rack_and_zero_points')
        self.assertEqual(plan['frames'][0]['end_seconds'],67)

    def test_missing_video_frames_are_flagged_not_invented(self):
        data=reads((1,0),0,6)+reads((3,0),40,8)
        plan=self.api().plan_frames(data,self.api().stable_states(data),duration=100)
        self.assertEqual(len(plan['frames']),2)
        self.assertTrue(plan['frames'][1]['needs_review'])
        self.assertIn('score_jump',plan['frames'][1]['review_reasons'])

    def test_no_reliable_score_is_an_explicit_failure(self):
        with self.assertRaisesRegex(ValueError,'score'):self.api().plan_frames([],[],duration=100)

    def test_opening_rack_before_score_overlay_is_not_lost(self):
        data=reads((0,0),0,15)+reads((0,1),100,20)
        for r in data:
            if r['seconds']>=100:r.update(points_left=0,points_right=0)
        data += [dict(seconds=t,left=None,right=None,rack_score=.85,image='early-rack.jpg') for t in (82,83,84)]
        plan=self.api().plan_frames(data,self.api().stable_states(data),200,5)
        self.assertEqual(plan['frames'][1]['start_seconds'],77)
        self.assertEqual(plan['frames'][1]['evidence_image'],'early-rack.jpg')
        self.assertEqual(plan['frames'][1]['boundary_reason'],'rack_before_score_display')

    def test_first_game_keeps_intro_to_avoid_losing_first_break(self):
        data=reads((0,0),40,20)
        for r in data:r.update(points_left=0,points_right=0)
        plan=self.api().plan_frames(data,self.api().stable_states(data),200,5)
        self.assertEqual(plan['frames'][0]['start_seconds'],0)

    def test_old_replay_rack_cannot_cut_off_previous_live_play(self):
        data=reads((0,0),0,20)+reads((0,1),100,20)
        for r in data:
            r.update(points_left=50 if r['seconds']<100 else 0,points_right=20 if r['seconds']<100 else 0)
        data += [dict(seconds=t,left=None,right=None,rack_score=.85,image='old-replay.jpg') for t in (85.5,86.5)]
        plan=self.api().plan_frames(data,self.api().stable_states(data),200,5)
        self.assertEqual(plan['frames'][1]['start_seconds'],96)
        self.assertNotEqual(plan['frames'][1]['evidence_image'],'old-replay.jpg')

    def test_new_zero_score_before_late_rack_keeps_first_break(self):
        data=reads((6,7),0,20)+reads((7,7),100,20)
        for r in data:
            r.update(points_left=67 if r['seconds']<100 else 0,points_right=68 if r['seconds']<100 else 0)
            if r['seconds'] in (130,135,140):r['rack_score']=.85
        plan=self.api().plan_frames(data,self.api().stable_states(data),220,5)
        self.assertEqual(plan['frames'][1]['anchor_seconds'],100)
        self.assertLessEqual(plan['frames'][1]['start_seconds'],100)
        self.assertGreater(plan['frames'][1]['start_seconds'],95)

    def test_preroll_does_not_include_previous_live_score_read(self):
        data=reads((0,0),0,20)+reads((0,1),96,20)
        for r in data:r.update(points_left=50 if r['seconds']<96 else 0,points_right=0)
        plan=self.api().plan_frames(data,self.api().stable_states(data),220,5)
        self.assertGreater(plan['frames'][1]['start_seconds'],95)
        self.assertLessEqual(plan['frames'][1]['start_seconds'],96)

    def test_history_records_only_single_winner_increments(self):
        data=reads((2,5),0)+reads((3,5),30)+reads((3,6),60)
        report=self.api().score_history(self.api().stable_states(data))
        self.assertTrue(report['valid'])
        self.assertEqual(report['records'][0]['expected_next'],[[3,5],[2,6]])
        self.assertEqual([r['score'] for r in report['records']],[[2,5],[3,5],[3,6]])

    def test_history_never_invents_a_missing_intermediate_winner(self):
        data=reads((2,5),0)+reads((3,6),30)
        report=self.api().score_history(self.api().stable_states(data))
        self.assertFalse(report['valid'])
        self.assertEqual(report['issues'][0]['expected_next'],[[3,5],[2,6]])
        self.assertEqual(len(report['records']),2)

    def test_history_rejects_any_new_frame_after_match_win(self):
        data=reads((8,9),0)+reads((8,10),30)+reads((9,10),60)
        report=self.api().score_history(self.api().stable_states(data))
        self.assertFalse(report['valid'])
        self.assertEqual(report['issues'][0]['reason'],'change_after_terminal_score')


if __name__=='__main__':unittest.main()
