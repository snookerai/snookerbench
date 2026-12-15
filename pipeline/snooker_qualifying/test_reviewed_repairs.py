import copy,gzip,json,unittest
from pathlib import Path
from contact_recovery import recover_contact
from event_routes import stationary_anchor
from rest_repair import repair_terminal
from batch_checks import normalized_windows

CASES=Path(__file__).parent/'fixtures/reviewed_batch.json.gz'
class ReviewedRepairs(unittest.TestCase):
 @classmethod
 def setUpClass(cls): cls.cases=json.load(gzip.open(CASES,'rt'))
 def test_p1_repeated_weak_detector_support(self):
  c=self.cases[3];p,_=stationary_anchor(c['previous']['observed_cue_track'],c['shot'],c['rows'])
  self.assertIsNotNone(p['pixel']);self.assertLess(p['time_s'],c['shot']['strike_time_s'])
  self.assertLess(abs(p['pixel'][0]-865.75),2);self.assertLess(p['confidence'],.6)
 def test_p1_single_weak_detection_is_not_enough(self):
  c=self.cases[3];rows=[r for r in c['rows'] if abs(r['time_s']-571.84)<.001]
  p,_=stationary_anchor(c['previous']['observed_cue_track'][:1],c['shot'],rows)
  self.assertIsNone(p['pixel'])
 def test_static_tail_with_unknown_next_onset(self):
  c=self.cases[4];route=c['event']['event_route'];old=copy.deepcopy(route)
  p=repair_terminal(route,c['rows'],371.041,static_tail_end=371.85)
  self.assertIsNotNone(p['points'][-1]['pixel']);self.assertAlmostEqual(p['points'][-1]['pixel'][1],638.36,delta=2)
  self.assertEqual(route,old);self.assertEqual(p['points'][:-1],route['points'][:-1])
 def test_static_tail_must_not_follow_next_stroke(self):
  c=self.cases[4];rows=copy.deepcopy(c['rows'])
  for r in rows:
   if r['time_s']>371.04:
    for b in r['balls']:
     if b['colour']=='cue_ball':b['pixel'][0]+=50
  p=repair_terminal(c['event']['event_route'],rows,371.041,static_tail_end=372)
  self.assertIsNone(p['points'][-1]['pixel'])
 def test_roundoff_window_boundary_decoded_once(self):
  self.assertEqual(normalized_windows([[595,596.0],[596.0000000000001,597]]),[[595,597]])
 def test_cue_response_can_locate_contact_without_object_motion(self):
  c=self.cases[1];rec=c['event']['contact_recovery_attempt'];source=[dict(r,balls=[b for b in r['balls'] if b['colour']=='cue_ball']) for r in rec['source_rows']]
  r=recover_contact(c['shot'],c['previous']['observed_cue_track'],c['rows'],source,[])
  self.assertIsNotNone(r['contact']);self.assertEqual(r['contact']['target_seed_index'],3)
  self.assertTrue(543.56<r['contact']['time_s']<543.68)
 def test_all_three_reviewed_contacts(self):
  for c in self.cases[:3]:
   with self.subTest(shot=c['shot']['id']):
    a=c['event']['contact_recovery_attempt'];r=recover_contact(c['shot'],c['previous']['observed_cue_track'],c['rows'],a['source_rows'],a['pocket_candidates'])
    self.assertIsNotNone(r['contact'])

class CueResponseSafetyTests(unittest.TestCase):
 def test_straight_pass_is_not_collision(self):
  from contact_recovery import cue_response_contact
  cue=[dict(time_s=i*.04,pixel=[i*10,0]) for i in range(20)]
  coarse=dict(time_s=.2,pixel=[50,0],nominal_radius_sum_px=20,uncertainty_px=4)
  self.assertIsNone(cue_response_contact(cue,dict(pixel=[70,0]),coarse))
 def test_gap_does_not_certify_cue_response(self):
  from contact_recovery import cue_response_contact
  cue=[dict(time_s=0,pixel=[0,0])]+[dict(time_s=.5+i*.04,pixel=[80,i]) for i in range(4)]
  self.assertIsNone(cue_response_contact(cue,dict(pixel=[100,0]),dict(time_s=.49,pixel=[80,0],nominal_radius_sum_px=20,uncertainty_px=4)))
