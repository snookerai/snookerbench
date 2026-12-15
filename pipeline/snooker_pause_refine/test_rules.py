import unittest
from rules import proposal_windows, continuous_cores, score_context, decisions


class RulesTests(unittest.TestCase):
    def test_proposal_survives_crossing_old_game_boundary(self):
        rows=[dict(seconds=t,table_visible=not 400<=t<=1010,left=None if 400<=t<=1010 else 1,right=0) for t in range(0,1201,5)]
        found=proposal_windows(rows,1200)
        self.assertEqual(found,[dict(start_seconds=355,end_seconds=1055,signals=['metadata'])])

    def test_missing_observations_or_visible_play_split_continuous_core(self):
        records=[dict(seconds=t,wide=True) for t in range(0,301,15) if not 105<=t<=180]
        self.assertEqual([(x[0]['seconds'],x[-1]['seconds']) for x in continuous_cores(records)],[(0,90),(195,300)])
        records=[dict(seconds=t,wide=t!=150) for t in range(0,301,15)]
        self.assertEqual([(x[0]['seconds'],x[-1]['seconds']) for x in continuous_cores(records)],[(0,135),(165,300)])

    def test_global_score_context_does_not_depend_on_which_old_clip_contains_pause(self):
        rows=[dict(seconds=t,left=2 if t<400 else 3,right=1) for t in range(0,1201,5) if t<400 or t>1000]
        frames=[dict(frame_score=[2,1]),dict(frame_score=[3,1])]
        self.assertTrue(score_context(rows,400,1000,frames)['valid'])
        for r in rows:r['left']=2
        self.assertFalse(score_context(rows,400,1000,frames)['valid'])

    def test_human_negative_vetoes_automatic_removal(self):
        rows=[dict(seconds=t,left=1 if t<300 else 2,right=0) for t in range(0,1001,5) if t<300 or t>700]
        frames=[dict(frame_score=[1,0]),dict(frame_score=[2,0])]
        records=[dict(seconds=t,wide=300<=t<=690) for t in range(0,1001,15)]
        result=decisions(records,rows,frames,[dict(start_seconds=500,end_seconds=550)])
        self.assertEqual(len(result),1)
        self.assertFalse(result[0]['auto_eligible'])
        self.assertIn('human_negative_conflict',result[0]['review_reasons'])

    def test_long_arena_with_unchanged_score_is_review_only(self):
        rows=[dict(seconds=t,left=1,right=0) for t in range(0,1001,5)]
        records=[dict(seconds=t,wide=300<=t<=690) for t in range(0,1001,15)]
        result=decisions(records,rows,[dict(frame_score=[1,0])],[])
        self.assertFalse(result[0]['auto_eligible'])
        self.assertIn('frame_score_change_not_confirmed',result[0]['review_reasons'])

    def test_scoreboard_can_update_to_zero_before_arena_pause_begins(self):
        rows=[]
        for t in range(0,1201,5):
            if 420<=t<=1000:continue
            new=t>=390
            rows.append(dict(seconds=t,left=3 if new else 2,right=1,points_left=0 if new else 60,points_right=0 if new else 20))
        frames=[dict(frame_score=[2,1]),dict(frame_score=[3,1])]
        checked=score_context(rows,420,1000,frames)
        self.assertTrue(checked['valid'])
        self.assertEqual(checked['mode'],'score_updated_before_pause')

    def test_accepted_core_never_extends_beyond_observed_images(self):
        rows=[dict(seconds=t,left=1 if t<300 else 2,right=0) for t in range(0,1001,5) if t<300 or t>700]
        frames=[dict(frame_score=[1,0]),dict(frame_score=[2,0])]
        records=[dict(seconds=t,wide=300<=t<=690) for t in range(0,1001,15)]
        result=decisions(records,rows,frames,[])
        self.assertTrue(result[0]['auto_eligible'])
        self.assertEqual((result[0]['start_seconds'],result[0]['end_seconds']),(305,685))


if __name__=='__main__':unittest.main()
