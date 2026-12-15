import unittest
from contact_recovery import motion_led_contact

def sample():
 seed=dict(colour='red',pixel=[100,100],radius_px=10,confidence=.9)
 cue=[dict(time_s=round(i*.04,6),pixel=[80+200*(i*.04-.4),100],confidence=.9,radius_px=10) for i in range(14)]
 rr=[]
 for i in range(20):
  t=round(i*.04,6);rr.append(dict(time_s=t,balls=[dict(seed,pixel=[100+max(0,t-.4)*160,100])]))
 return seed,cue,rr
class MotionLedTests(unittest.TestCase):
 def test_joint_motion_without_sampled_contact(self):
  s,c,r=sample();out=motion_led_contact(s,c,r,[],0,1)
  self.assertTrue(out);self.assertLess(abs(out[0][1]['time_s']-.4),.03)
  self.assertFalse(out[0][1]['training_mask'])
 def test_static_target_does_not_support_contact(self):
  s,c,r=sample()
  for row in r:row['balls'][0]['pixel']=[100,100]
  self.assertEqual(motion_led_contact(s,c,r,[],0,1),[])
 def test_unbracketed_or_discontinuous_cue_is_rejected(self):
  s,c,r=sample();c=[p for p in c if p['time_s']<.25 or p['time_s']>.48]
  self.assertEqual(motion_led_contact(s,c,r,[],0,1),[])
 def test_no_static_object_witness_no_recovery(self):
  s,c,r=sample();r=[row for row in r if row['time_s']>.4]
  self.assertEqual(motion_led_contact(s,c,r,[],0,1),[])
if __name__=='__main__':unittest.main()

class RealContactRegression(unittest.TestCase):
 def test_hallworth_long_flight_recovers_by_motion_without_colour_gate(self):
  import gzip,json
  from pathlib import Path
  from contact_recovery import recover_contact
  f=json.load(gzip.open(Path(__file__).parent/'fixtures/hallworth-long-first-flight.json.gz','rt'))
  short=[r for r in f['source_rows'] if r['time_s']<=f['shot']['strike_time_s']+2]
  self.assertIsNone(recover_contact(f['shot'],f['track'],[],short,[])['contact'])
  full=recover_contact(f['shot'],f['track'],[],f['source_rows'],[])['contact']
  self.assertIsNotNone(full)
  self.assertEqual(full['target_colour'],'red')
  self.assertTrue(580.88<full['time_s']<580.94)
  self.assertTrue(1450<full['pixel'][0]<1465 and 860<full['pixel'][1]<875)
  self.assertEqual(full['method'],'motion_led_joint_contact_without_sampled_envelope')

class WindowTests(unittest.TestCase):
 def test_extended_window_stops_at_next_stroke_later_event_and_source_window(self):
  from batch_contact import contact_window
  shot=dict(strike_time_s=10);pts=[{}, {}, dict(time_s=14)]
  cfg=dict(windows=[[9,12],[13,30]])
  self.assertEqual(contact_window(shot,pts,cfg,search_end=20,seconds=6),(9.4,12))
  cfg['windows']=[[0,30]]
  self.assertEqual(contact_window(shot,pts,cfg,search_end=13,seconds=6),(9.4,13))
  self.assertEqual(contact_window(shot,pts,cfg,search_end=20,seconds=6),(9.4,14))

class FirstImpactGuardTests(unittest.TestCase):
 def test_later_motion_led_k_ball_cannot_overrule_earlier_cue_response(self):
  from unittest.mock import patch
  from contact_recovery import recover_contact
  s,c,r=sample();s2=dict(s,pixel=[300,100]);inventory=[s,s2]
  shot=dict(strike_time_s=0,ball_inventory=inventory)
  later=dict(time_s=.7,pixel=[280,100],motion_evidence_method='local_source_object_motion',method='source_cue_incoming_and_measured_object_outgoing_joint_geometry')
  early=dict(time_s=.4,pixel=[80,100],uncertainty_px=4)
  def coarse(cue,tmp):
   return dict(pixel=None) if tmp['target_id']=='local-seed-0' else dict(pixel=[80,100],time_s=.4,nominal_radius_sum_px=20)
  with patch('contact_recovery.contact_event',side_effect=coarse),patch('contact_recovery.motion_led_contact',return_value=[(1,later)]),patch('contact_recovery.local_motion_hypotheses',return_value=[]),patch('contact_recovery.cue_response_contact',return_value=early):
   result=recover_contact(shot,c,[],[],[])
  self.assertEqual(len(result['candidates']),2)
  self.assertIsNone(result['contact'])
