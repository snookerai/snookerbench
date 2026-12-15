import copy
"""Contact recovery must use motion evidence, not scoring labels or pocket guesses."""
import unittest
import numpy as np
from contact_recovery import motion_fit, locate_from_motion, recover_contact

class ContactRecoveryTests(unittest.TestCase):
    def test_reverse_ray_stores_cue_centre_not_contact_surface(self):
        cue=[dict(time_s=t,pixel=[100*t,0]) for t in [.4,.5,.6,.7,.76]]+[dict(time_s=.84,pixel=[80,1.2])]
        motion=[dict(time_s=t,pixel=[100+100*(t-.8),0]) for t in [.84,.88,.92]]
        p=locate_from_motion(cue,[100,0],20,motion,.8)
        self.assertAlmostEqual(p['pixel'][0],80,delta=1)
        self.assertAlmostEqual(p['contact_surface_pixel'][0],90,delta=1)
        self.assertAlmostEqual(p['time_s'],.8,delta=.02)
        self.assertFalse(p['observed']);self.assertFalse(p['training_mask'])

    def test_motion_fit_rejects_static_target(self):
        points=[dict(time_s=t,pixel=[100,0]) for t in [.84,.88,.92]]
        self.assertIsNone(motion_fit(points,[100,0]))

    def test_pocket_direction_without_measured_motion_is_insufficient(self):
        cue=[dict(time_s=t,pixel=[100*t,0]) for t in [.4,.5,.6,.7,.76]]+[dict(time_s=.84,pixel=[80,1.2])]
        self.assertIsNone(locate_from_motion(cue,[100,0],20,[],.8))

    def test_outgoing_line_must_pass_through_original_ball(self):
        points=[dict(time_s=t,pixel=[100+100*(t-.8),25]) for t in [.84,.88,.92]]
        self.assertIsNone(locate_from_motion([dict(time_s=t,pixel=[100*t,0]) for t in [.4,.5,.6,.7,.76]]+[dict(time_s=.84,pixel=[80,1.2])], [100,0],20,points,.8))

    def test_unknown_identity_can_be_recovered_from_motion(self):
        rows=[]
        for i in range(31):
            t=i*.04
            cue=[100*t,0] if t<=.8 else [80,30*(t-.8)]
            target=[100,0] if t<=.8 else [100+100*(t-.8),0]
            rows.append(dict(time_s=t,balls=[dict(colour='cue_ball',pixel=cue,confidence=.9,radius_px=10),dict(colour='red',pixel=target,confidence=.9,radius_px=10)]))
        shot=dict(strike_time_s=.04,target_id=None,ball_inventory=[dict(colour='cue_ball',pixel=[0,0],radius_px=10,confidence=.9),dict(colour='red',pixel=[100,0],radius_px=10,confidence=.9)])
        track=[dict(time_s=r['time_s'],**r['balls'][0]) for r in rows]
        result=recover_contact(shot,track,rows,[],[])
        self.assertIsNotNone(result['contact'])
        self.assertEqual(result['target']['colour'],'red')
        self.assertAlmostEqual(result['contact']['pixel'][0],80,delta=4)

    def test_camera_change_cannot_support_first_contact(self):
        shot=dict(strike_time_s=0,target_id=None,ball_inventory=[])
        self.assertIsNone(recover_contact(shot,[],[dict(time_s=0,view_eligible=False,balls=[])],[],[])['contact'])


class SourceFrameRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import gzip,json
        from pathlib import Path
        with gzip.open(Path(__file__).parent/'fixtures/p2_source_motion_regressions.json.gz','rt') as f:cls.cases=json.load(f)

    def test_all_thirteen_first_contacts_match_reviewed_source_windows(self):
        for case in self.cases:
            with self.subTest(video=case['alias'],shot=case['shot']['id']):
                r=recover_contact(case['shot'],case['track'],case['rows'],case['source_rows'],case['pocket_candidates'])
                p=r['contact'];self.assertIsNotNone(p)
                self.assertEqual(p['target_seed_index'],case['expected_seed'])
                lo,hi=case['reviewed_contact_window_s'];self.assertTrue(lo<=p['time_s']<=hi)
                self.assertGreaterEqual(len(p['target_support']),2)
                self.assertGreaterEqual(len(p['cue_support']),2)
                self.assertFalse(p['training_mask'])
                if r['camera_cut_s'] is not None:
                    self.assertLess(max(x['time_s'] for x in p['target_support']+p['cue_bracket']),r['camera_cut_s'])

    def test_absent_motion_does_not_get_filled_by_known_scoring_colour(self):
        import copy
        c=copy.deepcopy(next(c for c in self.cases if c['alias']=='zhou' and c['shot']['id']=='shot-030'))
        c['source_rows']=[dict(r,balls=[b for b in r['balls'] if b['colour']=='cue_ball']) for r in c['source_rows']]
        r=recover_contact(c['shot'],c['track'],c['rows'],c['source_rows'],[])
        self.assertIsNone(r['contact'])


class RecoveryExportTests(unittest.TestCase):
    def test_recovery_preserves_later_banks_and_observations(self):
        from recover_contacts import apply_recovery
        import copy
        nodes=[dict(name='p1',kind='stationary_start',pixel=[0,0],time_s=0),dict(name='p2',kind='first_contact',pixel=None,time_s=None),dict(name='p3',kind='cushion',pixel=[90,0],time_s=2),dict(name='p4',kind='cushion',pixel=[100,10],time_s=3),dict(name='p5',kind='rest',pixel=[50,10],time_s=4)]
        edges=[dict(start=a['name'],end=b['name'],status='unresolved') for a,b in zip(nodes,nodes[1:])]
        route=dict(cue_points=nodes,cue_edges=edges,event_route=dict(points=copy.deepcopy(nodes),edges=copy.deepcopy(edges),gaps=[dict(window=[.1,1.1],reasons=['missing_or_rejected_measurements'])],blockers=['first_contact_unresolved','unresolved_observation_intervals'],source_observations=[dict(pixel=[0,0])]))
        original=copy.deepcopy(route)
        rec=dict(contact=dict(name='p2',kind='first_contact',pixel=[10,0],time_s=1,training_mask=False),target=dict(colour='red'))
        r=apply_recovery(route,rec,'red-01')
        self.assertEqual(route,original)
        self.assertEqual(r['cue_points'][2:],original['cue_points'][2:])
        self.assertEqual(r['event_route']['gaps'],original['event_route']['gaps'])
        self.assertEqual(r['cue_edges'][0]['missing_measurement_display'],'dashed_geometric_inference')
        self.assertNotIn('first_contact_unresolved',r['event_route']['blockers'])

if __name__=='__main__':unittest.main()

class RecoveredTargetMetadataTests(unittest.TestCase):
    def test_new_target_invalidates_old_pocket_line_and_cross_shot_uid(self):
        from recover_contacts import synchronize_target_metadata
        result=dict(target_id='blue-01',target_colour='blue',target_uid='visit/shot-001/red-01',
                    target_pot_line=dict(points=[dict(pixel=[500,500]),dict(pixel=[1000,1000])]),
                    contact_recovery=dict(target=dict(pixel=[100,100])))
        synchronize_target_metadata(result,dict(target_id='red-01',target_colour='red'))
        self.assertIsNone(result['target_pot_line']);self.assertIsNone(result['target_uid'])
    def test_consistent_existing_target_line_is_preserved(self):
        from recover_contacts import synchronize_target_metadata
        result=dict(target_id='red-01',target_colour='red',target_uid='visit/shot-001/red-01',
                    target_pot_line=dict(points=[dict(pixel=[100,100]),dict(pixel=[1000,1000])]),
                    contact_recovery=dict(target=dict(pixel=[101,100])))
        old=copy.deepcopy(result)
        synchronize_target_metadata(result,dict(target_id='red-01',target_colour='red'))
        self.assertEqual(result,old)
