import copy,gzip,json,unittest
from pathlib import Path
import numpy as np
from event_routes import subsequent_events
from export_events import draw_events

class CornerRegressionTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  with gzip.open(Path(__file__).parent/'fixtures/corner_bank_regression.json.gz','rt') as f:cls.bank=json.load(f)
 def test_source_supported_bank_survives_low_detector_confidence(self):
  c=self.bank;route=c['route']['event_route'];track=copy.deepcopy(route['accepted_observations']);source=copy.deepcopy(c['source_track'])
  for p in source:p['validated_source_track']=True
  combined={round(p['time_s'],5):p for p in track};combined.update({round(p['time_s'],5):p for p in source});track=[combined[k] for k in sorted(combined)]
  gaps=[dict(window=[a['time_s'],b['time_s']],reasons=['missing_or_rejected_measurements']) for a,b in zip(track,track[1:]) if b['time_s']-a['time_s']>.081]
  later,_=subsequent_events(track,route['points'][1],route['points'][-1],c['shot'],c['quad'],gaps)
  banks=[p for p in later if p['kind']=='cushion']
  self.assertEqual([p['rail_id'] for p in banks],[0,1])
  self.assertTrue(4364.40<=banks[0]['time_s']<=4364.52)
  self.assertFalse(banks[0]['training_mask'])
 def test_explicit_unknown_camera_path_is_visible_but_not_solid(self):
  points=[dict(name='p2',pixel=[50,100],time_s=0,kind='first_contact'),dict(name='p3',pixel=[350,100],time_s=4,kind='rest')]
  r=dict(points=points,edges=[dict(start='p2',end='p3',missing_measurement_display='dashed_unknown_path')],gaps=[dict(window=[.1,3.9],reasons=['camera_interruption'])],accepted_observations=[dict(pixel=[60,100],time_s=.1),dict(pixel=[340,100],time_s=3.9)])
  im=draw_events(np.zeros((200,400,3),np.uint8),r)
  lit=np.max(im[100,100:300],axis=1)>180
  self.assertGreater(lit.mean(),.25);self.assertLess(lit.mean(),.85)
 def test_unspecified_camera_gap_stays_unconnected(self):
  points=[dict(name='p2',pixel=[50,100],time_s=0,kind='first_contact'),dict(name='p3',pixel=[350,100],time_s=4,kind='rest')]
  r=dict(points=points,edges=[dict(start='p2',end='p3')],gaps=[dict(window=[.1,3.9],reasons=['camera_interruption'])],accepted_observations=[dict(pixel=[60,100],time_s=.1),dict(pixel=[340,100],time_s=3.9)])
  im=draw_events(np.zeros((200,400,3),np.uint8),r)
  self.assertEqual(int(im[100,100:300].max()),0)

class SourceContinuityTests(unittest.TestCase):
 def test_validated_silhouette_can_continue_past_last_cached_detection(self):
  from contact_recovery import source_cue_track
  cached=[dict(time_s=t,pixel=[100+100*t,100],confidence=.9,radius_px=10) for t in [0,.04,.08]]
  rows=[dict(time_s=round(i*.04,2),balls=[dict(colour='cue_ball',pixel=[100+4*i,100],radius_px=10,confidence=.45)]) for i in range(10)]
  result=source_cue_track(cached,rows)
  self.assertAlmostEqual(result[-1]['time_s'],.36)
  self.assertGreaterEqual(len(result),10)
 def test_source_only_tail_cannot_jump_to_a_remote_cue_like_object(self):
  from contact_recovery import source_cue_track
  cached=[dict(time_s=t,pixel=[100+100*t,100],confidence=.9,radius_px=10) for t in [0,.04,.08]]
  rows=[dict(time_s=round(i*.04,2),balls=[dict(colour='cue_ball',pixel=[100+4*i+(200 if i>=3 else 0),100],radius_px=10,confidence=.45)]) for i in range(10)]
  result=source_cue_track(cached,rows)
  self.assertLessEqual(result[-1]['time_s'],.08)
 def test_yellow_ball_generates_a_motion_proposal(self):
  import cv2
  from contact_source import proposals
  im=np.zeros((100,100,3),np.uint8);im[:]=[30,120,20];cv2.circle(im,(50,50),12,(0,230,255),-1)
  self.assertTrue(any(b['colour']=='yellow' and np.linalg.norm(np.array(b['pixel'])-[50,50])<2 for b in proposals(im,[0,0,100,100])))

class ContactTailTests(unittest.TestCase):
 def test_source_tail_allows_a_contact_response_near_an_object(self):
  from contact_recovery import source_cue_track
  cached=[dict(time_s=t,pixel=[100+750*t,100],confidence=.9,radius_px=10) for t in [0,.04,.08]]
  rows=[dict(time_s=t,balls=[dict(colour='cue_ball',pixel=xy,radius_px=10,confidence=.45)]) for t,xy in [(0,[100,100]),(.04,[130,100]),(.08,[160,100]),(.12,[190,100]),(.16,[190,104]),(.2,[190,108])]]
  # Object at 210: centre contact at 190, then the cue changes direction.
  result=source_cue_track(cached,rows,objects=[dict(colour='red',pixel=[210,100],radius_px=10)])
  self.assertAlmostEqual(result[-1]['time_s'],.2)

class MissingStrokeTests(unittest.TestCase):
 def test_source_contacts_without_a_detected_strike_or_target_identity(self):
  from corner_refinement import recover_missing_stroke
  with gzip.open(Path(__file__).parent/'fixtures/missing_stroke_contacts.json.gz','rt') as f:cases=json.load(f)
  expected=[('red',873.48,873.56),('yellow',4350.24,4350.36),('brown',4376.84,4376.96),('red',2948.52,2948.64)]
  for c,(colour,lo,hi) in zip(cases,expected):
   with self.subTest(alias=c['alias'],shot=c['shot']['id']):
    r=recover_missing_stroke(c['shot'],c['track'],c['rows'],c['source_rows'])
    self.assertIsNotNone(r['contact']);self.assertEqual(r['target']['colour'],colour)
    self.assertTrue(lo<r['contact']['time_s']<hi);self.assertFalse(r['contact']['training_mask'])
 def test_camera_boundary_is_not_an_incoming_trajectory(self):
  from corner_refinement import recover_missing_stroke
  with gzip.open(Path(__file__).parent/'fixtures/missing_stroke_contacts.json.gz','rt') as f:c=json.load(f)[3]
  # Keep only source observations after impact: no incoming support remains.
  c['source_rows']=[r for r in c['source_rows'] if r['time_s']>=2948.60]
  c['track']=[r for r in c['track'] if r['time_s']>=2948.60]
  r=recover_missing_stroke(c['shot'],c['track'],c['rows'],c['source_rows'])
  self.assertIsNone(r['contact'])

class SourceStartTests(unittest.TestCase):
 def test_misclassified_static_cue_can_be_anchored_from_repeated_source_silhouettes(self):
  from corner_refinement import source_start_anchor
  with gzip.open(Path(__file__).parent/'fixtures/missing_stroke_contacts.json.gz','rt') as f:c=json.load(f)[2]
  p=source_start_anchor(c['source_rows'],c['shot']['ball_inventory'],4376.58)
  self.assertIsNotNone(p);self.assertLess(np.linalg.norm(np.array(p['pixel'])-[1225,453]),3)
  self.assertGreaterEqual(len(p['support_times_s']),4);self.assertFalse(p['training_mask'])
 def test_moving_source_is_not_a_static_start(self):
  from corner_refinement import source_start_anchor
  rows=[dict(time_s=i*.04,balls=[dict(colour='cue_ball',pixel=[100+i*8,100],radius_px=10,source_measurement=True)]) for i in range(8)]
  self.assertIsNone(source_start_anchor(rows,[dict(colour='cue_ball',pixel=[100,100],radius_px=10)],.5))

class ExportIntegrityTests(unittest.TestCase):
 def test_refinement_inserts_two_banks_without_moving_first_contact_or_rest(self):
  from corner_refinement import refine_source_banks
  with gzip.open(Path(__file__).parent/'fixtures/corner_bank_regression.json.gz','rt') as f:c=json.load(f)
  old=c['route']['event_route'];new=refine_source_banks(old,c['shot'],c['quad'],c['source_track'])
  self.assertEqual(len(new['points']),5);self.assertEqual(new['points'][1],old['points'][1])
  self.assertEqual(new['points'][-1]['pixel'],old['points'][-1]['pixel'])
  self.assertEqual(new['source_observations'],old['source_observations'])
  self.assertEqual([p['rail_id'] for p in new['points'] if p['kind']=='cushion'],[0,1])
 def test_unknown_p2_never_gets_connected_through_to_later_bank(self):
  from corner_refinement import connect_event_gaps
  r=dict(points=[dict(name='p1',pixel=[0,0],time_s=0),dict(name='p2',pixel=None,time_s=None),dict(name='p3',pixel=[100,100],time_s=2)],gaps=[])
  connect_event_gaps(r)
  self.assertEqual([(e['start'],e['end']) for e in r['edges']],[('p1','p2'),('p2','p3')])
  self.assertTrue(all(e['status']=='unresolved' and 'missing_measurement_display' not in e for e in r['edges']))
 def test_cross_view_requires_redundant_anchors(self):
  from corner_refinement import cross_view_projection
  with self.assertRaises(ValueError):cross_view_projection([[0,0],[1,0],[1,1],[0,1]],[[0,0],[1,0],[1,1],[0,1]],[.5,.5])
 def test_cross_view_is_uncertain_and_excluded_from_truth(self):
  from corner_refinement import cross_view_projection
  src=[[940,655],[569,663],[1308,624],[1142,641],[634,644],[1575,629],[1438,627]]
  dst=[[1045.76,643.55],[968.81,801.5],[848.12,344.25],[971.64,499.57],[670.32,623.30],[1099.22,344.36],[972.86,344.86]]
  p=cross_view_projection(src,dst,[603,637])
  self.assertGreater(p['uncertainty_px'],40);self.assertFalse(p['observed']);self.assertFalse(p['training_mask'])

class UncertainEndpointTests(unittest.TestCase):
 def test_cross_view_start_is_not_drawn_as_a_measured_flight(self):
  from corner_refinement import connect_event_gaps
  r=dict(points=[dict(name='p1',pixel=[0,0],time_s=0,status='cross_view_geometry_candidate'),dict(name='p2',pixel=[100,0],time_s=1)],gaps=[])
  connect_event_gaps(r)
  self.assertEqual(r['edges'][0].get('missing_measurement_display'),'dashed_unknown_path')
  self.assertFalse(r['edges'][0]['path_known'])

if __name__=='__main__':unittest.main()
