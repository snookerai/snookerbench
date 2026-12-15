import copy,unittest
from endpoint_supplement import static_anchor,supplement_cached_endpoints

def rows(lo,hi,xy=(100,100)):
 return [dict(time_s=round(i*.04,6),view_eligible=True,balls=[dict(colour='cue_ball',pixel=list(xy),confidence=.9)]) for i in range(round(lo/.04),round(hi/.04)+1)]
def node(name,kind,pixel=None,t=None):return dict(name=name,kind=kind,pixel=pixel,time_s=t)
def route():
 return dict(points=[node('p1','stationary_start'),node('p2','first_contact',[400,400],2),node('p3','rest')],accepted_observations=[dict(pixel=[450,400],time_s=2.4,confidence=.9)],source_observations=[dict(pixel=[450,400],time_s=2.4)],blockers=['stationary_start_unresolved','rest_unresolved'],gaps=[])
def shot(sid='shot-001',strike=1,xy=(100,100),input_time=0):
 return dict(id=sid,strike_time_s=strike,input_time_s=input_time,ball_inventory=[dict(colour='cue_ball',pixel=list(xy),confidence=.9)])
class SupplementTests(unittest.TestCase):
 def test_static_requires_sustained_unique_observations(self):
  rr=rows(0,1)
  self.assertIsNotNone(static_anchor(rr,0,1,[100,100]))
  self.assertIsNone(static_anchor(rr[:3],0,1,[100,100]))
  for r in rr:r['balls']*=2
  self.assertIsNone(static_anchor(rr,0,1,[100,100]))
 def test_inventory_anchor_recovers_start_far_from_first_moving_track(self):
  r=route();s=shot();o=supplement_cached_endpoints(r,s,[s],rows(0,1))
  self.assertEqual(o['points'][0]['pixel'],[100,100]);self.assertEqual(r,route())
  self.assertEqual(o['points'][1],r['points'][1]);self.assertEqual(o['source_observations'],r['source_observations'])
 def test_p1_must_not_cross_camera_change(self):
  rr=rows(0,1);rr[1]['view_eligible']=False;s=shot()
  self.assertIsNone(supplement_cached_endpoints(route(),s,[s],rr)['points'][0]['pixel'])
 def test_rest_after_dropout_requires_independent_next_origin(self):
  s=shot();n=shot('shot-002',6,(700,700),5)
  o=supplement_cached_endpoints(route(),s,[s,n],rows(3,5,(700,700)))
  self.assertEqual(o['points'][-1]['pixel'],[700,700]);self.assertTrue(o['gaps']);self.assertNotIn('rest_unresolved',o['blockers'])
  n['ball_inventory'][0]['pixel']=[1000,1000]
  self.assertIsNone(supplement_cached_endpoints(route(),s,[s,n],rows(3,5,(700,700)))['points'][-1]['pixel'])
 def test_rest_cannot_borrow_next_stroke_or_cross_cut(self):
  s=shot();n=shot('shot-002',6,(700,700),5)
  self.assertIsNone(supplement_cached_endpoints(route(),s,[s,n],rows(6,8,(700,700)))['points'][-1]['pixel'])
  rr=rows(3,5,(700,700));rr[0]['view_eligible']=False
  self.assertIsNone(supplement_cached_endpoints(route(),s,[s,n],rr)['points'][-1]['pixel'])
 def test_no_next_strike_no_rest_fallback(self):
  s=shot();n=shot('shot-002',None,(700,700),5)
  for shots in ([s],[s,n]):self.assertIsNone(supplement_cached_endpoints(route(),s,shots,rows(3,5,(700,700)))['points'][-1]['pixel'])
 def test_known_points_and_repeat_are_immutable(self):
  s=shot();n=shot('shot-002',6,(700,700),5)
  rr=rows(0,1)+rows(3,5,(700,700));r=supplement_cached_endpoints(route(),s,[s,n],rr)
  self.assertEqual(r,supplement_cached_endpoints(r,s,[s,n],rr))
if __name__=='__main__':unittest.main()
