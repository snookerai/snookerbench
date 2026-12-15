import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pause_rules import candidates,score_bracket,adjust_frames

def fixture():
    rows=[]
    for t in range(0,1501,5):
        pause=400<=t<=1300;score=(2,1) if t<400 else (2,2)
        rows.append(dict(seconds=t,table_visible=not pause,left=None if pause else score[0],right=None if pause else score[1],points_left=20,points_right=0,image=str(t)))
    frames=[dict(frame_number=i+1,frame_score=[0,0],start_seconds=i*100,end_seconds=(i+1)*100,actual_start_seconds=i*100,actual_end_seconds=(i+1)*100) for i in range(3)]
    frames+= [dict(frame_number=4,frame_score=[2,1],start_seconds=300,end_seconds=1320,actual_start_seconds=300,actual_end_seconds=1320),dict(frame_number=5,frame_score=[2,2],start_seconds=1320,end_seconds=1500,actual_start_seconds=1320,actual_end_seconds=1500)]
    return rows,frames

class RulesTests(unittest.TestCase):
    def test_long_pause_at_four_is_candidate_but_not_live_long_game(self):
        rows,frames=fixture();found=candidates(rows,frames)
        self.assertEqual(len(found),1);self.assertEqual((found[0]['start_seconds'],found[0]['end_seconds'],found[0]['segment_index']),(400,1300,4))
        for r in rows:r.update(table_visible=True,left=2,right=1)
        self.assertEqual(candidates(rows,frames),[])
    def test_sampling_hole_cannot_be_treated_as_observed_pause(self):
        rows,frames=fixture();rows=[r for r in rows if not 410<=r['seconds']<=1290]
        self.assertEqual(candidates(rows,frames),[])
    def test_same_score_pause_during_game_does_not_pass_between_game_guard(self):
        rows,frames=fixture();c=candidates(rows,frames)[0];self.assertTrue(score_bracket(rows,c,frames)['valid'])
        for r in rows:
            if r['seconds']>1300:r.update(left=2,right=1)
        self.assertFalse(score_bracket(rows,c,frames)['valid'])
    def test_clean_plan_preserves_return_and_has_explicit_gap(self):
        _,frames=fixture();plan=adjust_frames(frames,4,405,1285)
        self.assertEqual(plan[3]['actual_end_seconds'],405);self.assertEqual(plan[4]['actual_start_seconds'],1285)
        self.assertEqual(plan[0],frames[0]);self.assertEqual(frames[3]['actual_end_seconds'],1320)
    def test_no_trimming_across_frames_or_later_than_existing_next_opening(self):
        _,frames=fixture()
        for end,resume in ((250,1285),(405,1350),(1290,1285)):
            with self.subTest(end=end,resume=resume),self.assertRaises(ValueError):adjust_frames(frames,4,end,resume)
    def test_prefix_pause_is_not_automatically_classified_as_tail(self):
        rows,frames=fixture();frames[3]['start_seconds']=390;frames[3]['actual_start_seconds']=390;c=candidates(rows,frames)[0]
        self.assertEqual(c['location'],'prefix_or_internal')

class GuardTests(unittest.TestCase):
    def test_score_missing_trigger_can_pass_full_arena_and_between_game_checks(self):
        from pause_rules import verify
        rows,frames=fixture()
        for row in rows:row['table_visible']=True
        c=candidates(rows,frames)[0]
        self.assertEqual(c['kind'],'score_missing')
        checked=verify(c,rows,frames,lambda path:dict(arena_pause=400<=int(path)<=1300))
        self.assertTrue(checked['auto_eligible'])
        self.assertEqual((checked['previous_game_end_seconds'],checked['next_game_start_seconds']),(405,1285))

    def test_score_missing_trigger_cannot_override_visible_play_or_missing_return(self):
        from pause_rules import verify
        rows,frames=fixture()
        for row in rows:row['table_visible']=True
        c=candidates(rows,frames)[0]
        self.assertFalse(verify(c,rows,frames,lambda path:dict(arena_pause=False))['auto_eligible'])
        checked=verify(c,rows,frames,lambda path:dict(arena_pause=True))
        self.assertFalse(checked['auto_eligible'])
        self.assertIn('return_to_game_not_confirmed',checked['review_reasons'])

    def test_ocr_loss_before_pause_preserves_the_intervening_live_play(self):
        from pause_rules import verify
        rows,frames=fixture()
        for row in rows:row['table_visible']=True
        c=candidates(rows,frames)[0]
        checked=verify(c,rows,frames,lambda path:dict(arena_pause=550<=int(path)<=1300))
        self.assertTrue(checked['auto_eligible'])
        self.assertEqual(checked['previous_game_end_seconds'],555)
        self.assertEqual(checked['next_game_start_seconds'],1285)

    def test_isolated_arena_like_shot_after_return_does_not_delete_returning_play(self):
        from pause_rules import verify
        rows,frames=fixture()
        for row in rows:row['table_visible']=True
        c=candidates(rows,frames)[0]
        checked=verify(c,rows,frames,lambda path:dict(arena_pause=400<=int(path)<=1220 or 1275<=int(path)<=1285))
        self.assertTrue(checked['auto_eligible'])
        self.assertEqual(checked['next_game_start_seconds'],1205)

    def test_intermittent_arena_samples_do_not_prove_a_continuous_pause(self):
        from pause_rules import verify
        rows,frames=fixture();c=candidates(rows,frames)[0]
        # All five diagnostic sample instants look like the arena, with play
        # between them. They must not authorize removing the whole interval.
        checked=verify(c,rows,frames,lambda path:dict(arena_pause=int(path) in (490,670,850,1030,1210)))
        self.assertFalse(checked['auto_eligible'])
        self.assertIn('continuous_arena_pause_not_confirmed',checked['review_reasons'])

    def test_supported_short_core_is_trimmed_without_cutting_its_live_lead_in(self):
        from pause_rules import verify
        rows,frames=fixture()
        for row in rows:
            if row['seconds']>580:row.update(table_visible=True,left=2,right=2)
        frames[3].update(end_seconds=600,actual_end_seconds=600)
        frames[4].update(start_seconds=600,actual_start_seconds=600)
        c=candidates(rows,frames)[0]
        self.assertEqual((c['start_seconds'],c['end_seconds']),(400,580))
        checked=verify(c,rows,frames,lambda path:dict(arena_pause=400<=int(path)<=405 or 445<=int(path)<=525 or 545<=int(path)<=575))
        self.assertTrue(checked['auto_eligible'])
        self.assertEqual((checked['previous_game_end_seconds'],checked['next_game_start_seconds']),(450,510))

    def test_dense_confirmed_core_can_be_shorter_than_most_of_the_rough_proposal(self):
        from pause_rules import verify
        rows,frames=fixture()
        for row in rows:
            if row['seconds']>580:row.update(table_visible=True,left=2,right=2)
        frames[3].update(end_seconds=600,actual_end_seconds=600)
        frames[4].update(start_seconds=600,actual_start_seconds=600)
        c=candidates(rows,frames)[0]
        checked=verify(c,rows,frames,lambda path:dict(arena_pause=445<=int(path)<=525))
        self.assertTrue(checked['auto_eligible'])
        self.assertEqual((checked['previous_game_end_seconds'],checked['next_game_start_seconds']),(450,510))

    def test_late_return_after_sampling_hole_cannot_extend_removal_beyond_core(self):
        from pause_rules import verify
        rows,frames=fixture()
        frames[3].update(end_seconds=1200,actual_end_seconds=1200)
        frames[4].update(start_seconds=1200,actual_start_seconds=1200)
        for row in rows:
            if row['seconds']>1000:row.update(table_visible=True,left=2,right=2)
        rows=[row for row in rows if not 1005<=row['seconds']<=1025]
        c=candidates(rows,frames)[0]
        self.assertEqual((c['start_seconds'],c['end_seconds']),(400,1000))
        self.assertEqual(c['location'],'tail')
        checked=verify(c,rows,frames,lambda path:dict(arena_pause=400<=int(path)<=1100))
        self.assertTrue(checked['auto_eligible'])
        self.assertEqual(checked['next_game_start_seconds'],1000)

    def test_confirmed_between_game_pause_is_not_blocked_by_local_ordinal(self):
        from pause_rules import verify
        rows,frames=fixture();c=dict(candidates(rows,frames)[0],expected_position=False)
        checked=verify(c,rows,frames,lambda path:dict(arena_pause=400<=int(path)<=1300))
        self.assertTrue(checked['auto_eligible']);self.assertFalse(checked['expected_position'])
    def test_fourth_game_and_dark_arena_cannot_override_same_score(self):
        from pause_rules import verify
        rows,frames=fixture();c=candidates(rows,frames)[0]
        def visual(path):return dict(arena_pause=400<=int(path)<=1300)
        self.assertTrue(verify(c,rows,frames,visual)['auto_eligible'])
        for r in rows:
            if r['seconds']>1300:r.update(left=2,right=1)
        checked=verify(c,rows,frames,visual);self.assertFalse(checked['auto_eligible']);self.assertIn('score_increment_not_confirmed',checked['review_reasons'])
    def test_missing_score_is_not_enough_when_visuals_show_play(self):
        from pause_rules import verify
        rows,frames=fixture();c=candidates(rows,frames)[0]
        checked=verify(c,rows,frames,lambda path:dict(arena_pause=False));self.assertFalse(checked['auto_eligible'])
