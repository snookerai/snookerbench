"""Final delivery policy: preserve play and all sub-ten-minute safe cores."""
import unittest
from conservative import decide_groups,feedback_intervals
from policy import FINAL_SETTINGS


class FinalPolicyTests(unittest.TestCase):
    def evaluate(self,end=850,positive=(),negative=(),unknown=()):
        observations=[dict(seconds=t,kind='wide' if 100<=t<=end and t not in unknown else None,image='x') for t in range(0,1401,5)]
        rows=[dict(seconds=t,left=1 if t<100 else 2,right=0) for t in range(0,1401,5)]
        return decide_groups(observations,rows,[dict(frame_score=[1,0]),dict(frame_score=[2,0])],positive,negative,settings=FINAL_SETTINGS)

    def test_raw_ten_minute_pause_is_kept_when_guards_leave_less_than_ten_minutes(self):
        result=self.evaluate(end=700)
        self.assertEqual(result[0]['disposition'],'kept_short')
        self.assertFalse(result[0]['auto_eligible'])

    def test_exact_ten_minute_safe_core_can_be_removed_with_return_evidence(self):
        result=self.evaluate(end=745)
        self.assertTrue(result[0]['auto_eligible'])
        self.assertEqual(result[0]['end_seconds']-result[0]['start_seconds'],600)

    def test_unknown_middle_frame_cannot_be_bridged_to_reach_ten_minutes(self):
        result=self.evaluate(end=1200,unknown=(650,))
        self.assertFalse(any(x['auto_eligible'] for x in result))

    def test_revised_human_boundary_can_shrink_but_never_expand_visual_core(self):
        result=self.evaluate(positive=[dict(start_seconds=150,end_seconds=800)])
        self.assertTrue(result[0]['auto_eligible'])
        self.assertEqual((result[0]['start_seconds'],result[0]['end_seconds']),(165,770))
        late=self.evaluate(positive=[dict(start_seconds=50,end_seconds=950)])
        self.assertEqual((late[0]['start_seconds'],late[0]['end_seconds']),(115,820))

    def test_uncertain_human_feedback_is_a_veto_and_raw_items_are_not_mutated(self):
        items=[dict(start_seconds=200,end_seconds=240,decision='uncertain'),dict(start_seconds=100,end_seconds=900,decision='rest')]
        positive,negative=feedback_intervals(items)
        self.assertEqual(items[0]['decision'],'uncertain')
        result=self.evaluate(positive=positive,negative=negative)
        self.assertFalse(any(x['auto_eligible'] for x in result))
        self.assertIn('human_negative_conflict',result[0]['review_reasons'])

if __name__=='__main__':unittest.main()
