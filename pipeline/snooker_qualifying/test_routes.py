import unittest
import numpy as np
from routes import bridge,rdp,target_pot_line,bound_shot_track,cue_polyline,retain_departure_anchor

QUAD=[[0,0],[1000,0],[1000,1000],[0,1000]]


def point(t):return dict(time_s=t,pixel=[200+100*t,500],radius_px=10,observed=True)


class RouteTests(unittest.TestCase):
    def test_target_unknown_prohibits_bridge(self):
        s=[point(i*.04) for i in range(20)]
        self.assertEqual(bridge(s[6],s[10],s[:7]+s[10:],QUAD)['status'],'unresolved')

    def test_straight_hidden_motion_recovered_and_flagged(self):
        s=[point(i*.04) for i in range(20)]
        r=bridge(s[6],s[10],s[:7]+s[10:],QUAD,target_verified=True)
        self.assertEqual(r['status'],'inferred_candidate')
        self.assertEqual(len(r['points']),3)
        self.assertTrue(all(not p['observed'] and not p['training_mask'] for p in r['points']))
        np.testing.assert_allclose(r['points'][1]['pixel'],point(.32)['pixel'],atol=1e-5)

    def test_obstacle_rejects_smooth_but_invalid_connection(self):
        s=[point(i*.04) for i in range(20)]
        r=bridge(s[6],s[10],s[:7]+s[10:],QUAD,[dict(pixel=[230,500],radius_px=10)],target_verified=True)
        self.assertIn('possible_hidden_object_contact',r['reasons'])

    def test_contact_guard(self):
        s=[point(i*.04) for i in range(20)]
        r=bridge(s[6],s[10],s[:7]+s[10:],QUAD,contact_times=[.3],target_verified=True)
        self.assertIn('possible_contact_inside_gap',r['reasons'])

    def test_rdp_preserves_bend(self):
        self.assertEqual(rdp([[0,0],[10,0],[20,0],[20,10],[20,20]],1),[0,2,4])

    def test_pot_does_not_follow_score_only(self):
        self.assertEqual(target_pot_line(dict(target_id=None),QUAD)['status'],'unresolved')

    def test_never_include_next_stroke(self):
        pp=[point(i*.04) for i in range(200)]
        track,audit=bound_shot_track(pp,0,2.)
        self.assertTrue(all(p['time_s']<1.88 for p in track))

    def test_stop_at_own_rest_before_later_motion(self):
        pp=[point(i*.04) for i in range(100)]
        for p in pp:
            if 1.2<=p['time_s']<=2.2:p['pixel']=[320,500]
        track,audit=bound_shot_track(pp,0)
        self.assertEqual(audit['status'],'own_sustained_rest_observed')
        self.assertLess(track[-1]['time_s'],2.2)

    def test_one_missing_camera_frame_breaks_line(self):
        pp=[point(i*.04) for i in range(20) if i!=10]
        shot=dict(strike_time_s=0,target_id='red-01',ball_inventory=[],camera_interruptions=[.4])
        r=cue_polyline(pp,shot,QUAD)
        self.assertEqual(r['gaps'][0]['reasons'],['camera_interruption'])
        self.assertTrue(any(e['status']=='unresolved' for e in r['edges']))

    def test_pot_line_cannot_use_motion_after_cut(self):
        shot=dict(target_id='red-01',target_initial_pixel=[500,500],strike_time_s=0,
            camera_interruptions=[.1],target_track=[dict(time_s=.2+i*.04,pixel=[600+i*100,500]) for i in range(4)])
        self.assertEqual(target_pot_line(shot,QUAD)['status'],'unresolved')

    def test_retains_real_low_confidence_stationary_anchor(self):
        row=dict(time_s=0,frame_index=0,pts=0,time_base='1/90000',balls=[dict(colour='cue_ball',pixel=[200,500],confidence=.27,radius_px=10)])
        track=[point(.08),point(.12)];bracket=dict(lower_s=0,last_static=dict(pixel=[200,500]))
        result=retain_departure_anchor(track,[row],bracket)
        self.assertEqual(result[0]['confidence'],.27)
        self.assertTrue(result[0]['observed']);self.assertFalse(result[0]['interpolated'])
        self.assertEqual(result[1:],track)
        row['view_eligible']=False
        self.assertEqual(retain_departure_anchor(track,[row],bracket),track)


if __name__=='__main__':unittest.main()
