"""User-reported screenshots: missing first edges and suppressed later banks."""
import copy
import gzip
import json
from pathlib import Path
import unittest

import numpy as np
from event_routes import event_route
from export_events import draw_events


class ScreenshotEventTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(Path(__file__).parent/'fixtures/screenshot_event_regressions.json.gz','rt') as f:
            cls.cases={(c['alias'],c['shot']['id']):c for c in json.load(f)}

    def run_case(self,alias,n):
        c=self.cases[alias,f'shot-{n:03}']
        return event_route(c['track'],c['shot'],c['quad'],c['rows'])

    def check_banks_without_contact(self,alias,n,rails,windows):
        r=self.run_case(alias,n)
        self.assertIsNone(r['points'][1]['pixel'])
        self.assertIsNone(r['points'][1]['time_s'])
        banks=[p for p in r['points'] if p['kind']=='cushion']
        self.assertEqual([p['rail_id'] for p in banks],rails)
        for p,(lo,hi) in zip(banks,windows):
            self.assertTrue(lo<=p['time_s']<=hi)
            self.assertFalse(p['observed'])
            self.assertFalse(p['training_mask'])
        self.assertFalse(any(p['kind']=='significant_turn' for p in r['points']))
        self.assertIn('first_contact_unresolved',r['blockers'])
        self.assertEqual(r['points'][2]['name'],'p3')

    def test_zhang033_retains_top_then_left_bank_with_unknown_p2(self):
        self.check_banks_without_contact('zhang',33,[0,3],[(6520.2,6520.6),(6521.2,6521.7)])

    def test_zhou020_retains_bottom_then_right_bank_with_unknown_target(self):
        self.check_banks_without_contact('zhou',20,[2,1],[(4233.0,4233.5),(4233.8,4234.3)])

    def check_dashed_first_edge(self,n):
        r=self.run_case('zhou',n);a,b=r['points'][:2]
        self.assertTrue(all(p['pixel'] is not None for p in (a,b)))
        self.assertTrue(r['gaps'])
        image=draw_events(np.zeros((1080,1920,3),np.uint8),r)
        # Sample the interior of the actual missing flight, away from labels.
        xy=np.rint(np.array(a['pixel'])+np.linspace(.2,.8,151)[:,None]*(np.array(b['pixel'])-a['pixel'])).astype(int)
        white=np.min(image[xy[:,1],xy[:,0]],axis=1)>225
        self.assertGreater(float(white.mean()),.2,'missing flight must remain visible')
        self.assertLess(float(white.mean()),.85,'missing flight must not become solid measured evidence')
        self.assertEqual(r['edges'][0]['status'],'unresolved')
        self.assertFalse(r['edges'][0]['training_mask'])

    def test_zhou006_has_dashed_missing_first_flight(self):self.check_dashed_first_edge(6)
    def test_zhou010_has_dashed_missing_first_flight(self):self.check_dashed_first_edge(10)
    def test_zhou011_has_dashed_missing_first_flight(self):self.check_dashed_first_edge(11)
    def test_zhou014_has_dashed_missing_first_flight(self):self.check_dashed_first_edge(14)

    def test_hallworth014_keeps_first_edge_and_recovers_static_rest(self):
        r=self.run_case('hallworth',14)
        self.assertEqual(r['edges'][0]['status'],'event_geometry')
        self.assertIsNotNone(r['points'][-1]['pixel'])
        self.assertLess(np.linalg.norm(np.asarray(r['points'][-1]['pixel'])-[1016.6,692.96]),1)
        self.assertGreaterEqual(len(r['points'][-1]['support_times_s']),8)
        self.assertFalse(any(p['kind']=='cushion' for p in r['points']))

    def test_hallworth015_does_not_invent_contact_or_connect_p1_to_rest(self):
        r=self.run_case('hallworth',15)
        self.assertIsNone(r['points'][1]['pixel'])
        self.assertEqual([p['kind'] for p in r['points']],['stationary_start','first_contact','rest'])
        self.assertFalse(any(e['start']=='p1' and e['end']=='p3' for e in r['edges']))

    def test_camera_gap_does_not_receive_a_dashed_first_flight(self):
        r=copy.deepcopy(self.run_case('zhou',11))
        for gap in r['gaps']:gap['reasons']=['camera_interruption']
        image=draw_events(np.zeros((1080,1920,3),np.uint8),r)
        a,b=r['points'][:2]
        xy=np.rint(np.array(a['pixel'])+np.linspace(.2,.7,101)[:,None]*(np.array(b['pixel'])-a['pixel'])).astype(int)
        self.assertLess(float((np.min(image[xy[:,1],xy[:,0]],axis=1)>225).mean()),.1)

    def test_unknown_contact_banks_do_not_cross_camera_cut(self):
        c=copy.deepcopy(self.cases['zhang','shot-033'])
        # A cut bracketing the first apparent rebound cannot support that bank.
        c['shot']['camera_interruptions']=[6520.38,6520.42]
        r=event_route(c['track'],c['shot'],c['quad'],c['rows'])
        self.assertFalse(any(p['kind']=='cushion' and 6520.2<p['time_s']<6520.6 for p in r['points']))


if __name__=='__main__':unittest.main()
