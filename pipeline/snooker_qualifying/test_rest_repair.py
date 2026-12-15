import copy,gzip,json,unittest
from pathlib import Path
from event_routes import rest_event

class RestRepairTests(unittest.TestCase):
 def test_real_static_support_survives_later_dropout(self):
  cases=json.loads(gzip.decompress((Path(__file__).parent/'fixtures/rest_regressions.json.gz').read_bytes()))
  for c in cases:
   with self.subTest(case=c['id']):
    original=copy.deepcopy(c['track']);r=rest_event(c['track'],c['after'])
    self.assertIsNotNone(r['pixel']);self.assertEqual(original,c['track'])
    self.assertLess(sum((a-b)**2 for a,b in zip(r['pixel'],c['expected']))**.5,3)
    self.assertGreaterEqual(len(r['support_times_s']),8)
 def test_short_segments_cannot_be_stitched_across_gaps(self):
  tr=[dict(time_s=1+g*.5+i*.04,pixel=[10,20],confidence=.9) for g in range(4) for i in range(5)]
  self.assertIsNone(rest_event(tr,0)['pixel'])
 def test_moving_tail_is_not_rest(self):
  tr=[dict(time_s=1+i*.04,pixel=[10+i*2,20],confidence=.9) for i in range(30)]
  self.assertIsNone(rest_event(tr,0)['pixel'])
 def test_low_confidence_tail_cannot_certify_rest(self):
  tr=[dict(time_s=1+i*.04,pixel=[10,20],confidence=.45) for i in range(30)]
  self.assertIsNone(rest_event(tr,0)['pixel'])

class TerminalExtensionTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.cases=json.loads(gzip.decompress((Path(__file__).parent/'fixtures/terminal_extension.json.gz').read_bytes()))
 def test_fu004_extends_existing_cache_and_keeps_contact_and_raw_evidence(self):
  from rest_repair import repair_terminal
  c=self.cases[0];original=copy.deepcopy(c);r=repair_terminal(c['route'],c['rows'],c['end'])
  self.assertEqual(c,original);self.assertEqual(r['points'][:-1],c['route']['points'][:-1])
  self.assertEqual(r['source_observations'],c['route']['source_observations'])
  self.assertAlmostEqual(r['points'][-1]['pixel'][0],1285.52,places=1)
  self.assertGreater(max(r['points'][-1]['support_times_s']),2591.08)
  self.assertNotIn('rest_unresolved',r['blockers'])
 def test_fu036_cut_does_not_invent_p4_or_accept_side_camera_jump(self):
  from rest_repair import repair_terminal
  c=self.cases[1];r=repair_terminal(c['route'],c['rows'],c['end'])
  self.assertIsNone(r['points'][-1]['pixel']);self.assertEqual(r['points'][-1]['reason'],'camera_interruption')
  self.assertEqual(r['terminal_last_observation']['time_s'],3010)
  self.assertEqual(len(r['terminal_audit']['rejected_observations']),3)
  self.assertEqual(r['points'][:-1],c['route']['points'][:-1])
 def test_next_stroke_boundary_prevents_borrowing_future_rest(self):
  from rest_repair import repair_terminal
  c=self.cases[0];r=repair_terminal(c['route'],c['rows'],2591.09)
  self.assertIsNone(r['points'][-1]['pixel'])
 def test_already_located_terminal_is_preserved(self):
  from rest_repair import repair_terminal
  c=copy.deepcopy(self.cases[0]);c['route']['points'][-1].update(pixel=[100,200],time_s=2591)
  r=repair_terminal(c['route'],c['rows'],c['end'])
  self.assertEqual(r['points'],c['route']['points'])
 def test_short_slow_drift_segment_is_not_stop(self):
  tr=[dict(time_s=1+i*.04,pixel=[10+i*.6,20],confidence=.9) for i in range(8)]
  self.assertIsNone(rest_event(tr,0)['pixel'])

class FinalStrokeFallbackTests(unittest.TestCase):
 def test_only_confirmed_frame_final_can_use_last_observation(self):
  from rest_repair import repair_terminal,confirmed_final_stroke
  c=TerminalExtensionTests.cases[1] if hasattr(TerminalExtensionTests,'cases') else json.loads(gzip.decompress((Path(__file__).parent/'fixtures/terminal_extension.json.gz').read_bytes()))[1]
  shot=dict(id='shot-036',frame=12,strike_time_s=3006.42)
  proof=dict(shot_id='shot-036',frame=12,frame_completed=True,no_further_strokes=True,evidence='reviewed source frame transition')
  checked=confirmed_final_stroke(shot,[shot],proof)
  r=repair_terminal(c['route'],c['rows'],c['end'],final_stroke_evidence=checked)
  self.assertEqual(r['points'][-1]['pixel'],c['route']['accepted_observations'][-1]['pixel'])
  self.assertEqual(r['points'][-1]['name'],'p4')
  self.assertEqual(r['points'][-1]['status'],'last_observation_fallback')
  self.assertFalse(r['points'][-1]['rest_confirmed'])
  self.assertFalse(r['points'][-1]['training_mask'])
  self.assertEqual(r['points'][:-1],c['route']['points'][:-1])
 def test_list_end_alone_is_not_frame_end_evidence(self):
  from rest_repair import confirmed_final_stroke
  self.assertIsNone(confirmed_final_stroke(dict(id='shot-036',frame=12),[],None))
 def test_next_stroke_in_same_frame_disables_fallback(self):
  from rest_repair import confirmed_final_stroke
  shot=dict(id='shot-004',frame=12,strike_time_s=2586)
  proof=dict(shot_id='shot-004',frame=12,frame_completed=True,no_further_strokes=True,evidence='stale audit')
  self.assertIsNone(confirmed_final_stroke(shot,[shot,dict(id='shot-005',frame=12,strike_time_s=2602)],proof))
 def test_final_confirmation_cannot_leak_to_another_shot(self):
  from rest_repair import confirmed_final_stroke
  proof=dict(shot_id='shot-036',frame=12,frame_completed=True,no_further_strokes=True,evidence='reviewed')
  self.assertIsNone(confirmed_final_stroke(dict(id='shot-035',frame=12),[],proof))
