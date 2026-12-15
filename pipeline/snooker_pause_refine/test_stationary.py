"""Regression: a compact red cluster can remain after the opening shot."""
from pathlib import Path
import unittest
from stationary import inspect_layout,same_layout,fresh_rack_distance
from conservative import make_observations,decide_groups

FIXTURES=Path(__file__).parent/'tests/fixtures'


class StationaryTests(unittest.TestCase):
    def test_break_is_not_stationary_even_when_legacy_rack_score_is_high(self):
        before=inspect_layout(FIXTURES/'revesz-wait-b.jpg')
        after=inspect_layout(FIXTURES/'revesz-after-break.jpg')
        self.assertFalse(same_layout(before,after)['stable'])

    def test_unchanged_waiting_table_survives_compression_and_small_exposure_changes(self):
        first=inspect_layout(FIXTURES/'reanne-wait-a.jpg')
        second=inspect_layout(FIXTURES/'reanne-wait-b.jpg')
        self.assertTrue(same_layout(first,second)['stable'])

    def test_ordinary_still_table_is_not_treated_as_a_missing_observation(self):
        first=inspect_layout(FIXTURES/'ryan-wait-a.jpg')
        self.assertTrue(first['valid'])

    def test_post_break_layout_cannot_become_a_new_fresh_rack_reference_match(self):
        fresh=inspect_layout(FIXTURES/'revesz-wait-b.jpg')
        played=inspect_layout(FIXTURES/'revesz-after-break.jpg')
        self.assertGreater(fresh_rack_distance(played,[fresh]),.03)
        self.assertLessEqual(fresh_rack_distance(fresh,[fresh]),.03)

    def test_image_to_cut_pipeline_stops_before_break_despite_late_human_end_and_unchanged_score(self):
        before=str(FIXTURES/'revesz-wait-b.jpg');after=str(FIXTURES/'revesz-after-break.jpg')
        rows=[dict(seconds=t,image=before if t<360 else after,table_visible=True,rack_score=.85,
                   points_left=0,points_right=0,left=2,right=0) for t in range(0,431,5)]
        records=[dict(seconds=r['seconds'],image=r['image'],wide=False) for r in rows]
        observations=make_observations(rows,records,[inspect_layout(before)])
        cuts=decide_groups(observations,rows,[dict(frame_score=[2,0])],[dict(start_seconds=0,end_seconds=430)],[])
        accepted=[c for c in cuts if c['auto_eligible']]
        self.assertEqual(len(accepted),1)
        self.assertLessEqual(accepted[0]['end_seconds'],330)

    def test_isolated_ocr_four_does_not_split_an_otherwise_identical_waiting_layout(self):
        before=str(FIXTURES/'revesz-wait-b.jpg')
        rows=[dict(seconds=t,image=before,table_visible=True,rack_score=.85,points_left=4 if t%95==0 else 0,
                   points_right=0,left=2,right=0) for t in range(0,431,5)]
        records=[dict(seconds=r['seconds'],image=r['image'],wide=False) for r in rows]
        observations=make_observations(rows,records,[inspect_layout(before)])
        cuts=decide_groups(observations,rows,[dict(frame_score=[2,0])],[dict(start_seconds=0,end_seconds=430)],[])
        self.assertTrue(any(c['auto_eligible'] and c['end_seconds']-c['start_seconds']>=300 for c in cuts))


if __name__=='__main__':unittest.main()
