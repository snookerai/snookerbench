import ast
import copy
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import cv2
import numpy as np
from batch_events import main


class BatchEventIntegrationTests(unittest.TestCase):
    def test_unknown_target_still_tests_black_and_red_motion(self):
        from batch_contact import measured_pocket_candidates
        shot=dict(target_id=None,ball_inventory=[dict(colour=c,pixel=[i*20,10],confidence=.9)
                  for i,c in enumerate(['cue_ball','black','red'])])
        seen=[]
        def probe(candidate,rows,quad):
            seen.append(candidate['target_colour'])
            return dict(hypotheses=[dict(points=[dict(pixel=[1,2])])])
        with patch('target_routes.outgoing_target',side_effect=probe):
            choices=measured_pocket_candidates(shot,[],[])
        self.assertEqual(seen,['black','red'])
        self.assertEqual([p['seed'] for p in choices],[1,2])

    def test_cached_real_shot_exports_current_events_and_quality(self):
        cases=json.loads(gzip.decompress((Path(__file__).parent/'fixtures/screenshot_event_regressions.json.gz').read_bytes()))
        case=next(c for c in cases if c['alias']=='hallworth' and c['shot']['id']=='shot-014')
        shot=copy.deepcopy(case['shot']); sid=shot['id']
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp)
            for folder in ('delivery_fields','recovered_v2','routes/'+sid):(base/folder).mkdir(parents=True)
            (base/'delivery_fields/shots.json').write_text(json.dumps([shot]))
            (base/'recovered_v2/detections.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in case['rows']))
            config=dict(player='Hallworth',frame=10,visit_id=shot['visit_id'],source='/not-opened.mp4',
                        windows=[[900,930]],table_corners=case['quad'],view_min_iou=.72)
            (base/'routes/source_config.json').write_text(json.dumps(config))
            previous=dict(id=sid,visit_id=shot['visit_id'],cue_points=[dict(pixel=[1,2])],
                          observed_cue_track=case['track'],target_pot_line=dict(points=[]),
                          strike_time_s=shot['strike_time_s'],input_time_s=shot['pre_image_time_s'],
                          target_id=shot['target_id'],target_colour=shot['target_colour'],ball_class=shot['ball_class'])
            (base/'routes/routes.json').write_text(json.dumps([previous]))
            image=np.zeros((1080,1920,3),np.uint8)
            for name in ('input.jpg','polyline.jpg'):cv2.imwrite(str(base/'routes'/sid/name),image)
            with patch('sys.argv',['batch_events.py','--base',str(base)]):main()
            result=json.loads((base/'events/visit/routes.json').read_text())[0]
            self.assertEqual(result['cue_points'][0]['kind'],'stationary_start')
            self.assertEqual(result['cue_points'][1]['kind'],'first_contact')
            self.assertIsNotNone(result['cue_points'][1]['pixel'])
            original_by_time={p['time_s']:p for p in result['event_route']['source_observations']}
            for p in case['track']:
                self.assertEqual(original_by_time[p['time_s']]['pixel'],p['pixel'])
                self.assertEqual(original_by_time[p['time_s']]['pts'],p['pts'])
            quality=json.loads((base/'events/batch_quality.json').read_text())
            self.assertTrue(quality['passed']); self.assertEqual(quality['shots'],1)
            self.assertTrue((base/'events/visit'/sid/'after.jpg').is_file())

    def test_python310_syntax(self):
        for path in Path(__file__).parent.glob('*.py'):
            with self.subTest(file=path.name):ast.parse(path.read_text(),feature_version=(3,10))


if __name__=='__main__':unittest.main()
