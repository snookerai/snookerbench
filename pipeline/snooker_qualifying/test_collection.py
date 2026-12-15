import csv,io,json,tempfile,unittest
from pathlib import Path
from collection_visits import extract_visits
from collection_run import inventory,collection_stages


def score_states(points):
    states=[];total=0
    for i,n in enumerate([0]+points):
        total+=n
        states.append(dict(scores=[total,0],activeSide=0,frameId=10,originalTimeS=i*10,
            stableThroughS=i*10+9,scoreImage=f'{i}.jpg',crosscheck={'agrees':True},
            digitEvidence=[{'confidence':.99},{'confidence':.99}]))
    return states


class VisitsTest(unittest.TestCase):
    def test_long_break_and_clearance(self):
        states=score_states([1,7]*8+[2,3,4,5,6,7])
        visits,_=extract_visits(states,states)
        self.assertEqual([v['points'] for v in visits],[91])
    def test_yellow_after_last_red_repeated(self):
        states=score_states([1,7]*7+[1,2,2,3,4,5,6,7])
        visits,_=extract_visits(states,states)
        self.assertEqual([v['points'] for v in visits],[86])
    def test_earlier_yellow_does_not_license_arbitrary_colours(self):
        states=score_states([1,2]+[1,7]*7+[4,5])
        visits,_=extract_visits(states,states)
        self.assertEqual([v['points'] for v in visits],[59])
        self.assertEqual(visits[0]['end_reason'],'score_sequence_ambiguous')
    def test_opponent_turn_not_joined(self):
        states=score_states([1,7]*8)
        raw=states+[dict(originalTimeS=79.5,activeSide=1)]
        self.assertEqual(extract_visits(states,raw)[0],[])
    def test_disagreement_breaks_visit(self):
        states=score_states([1,7]*8);states[8]['crosscheck']['agrees']=False
        self.assertEqual(extract_visits(states,states)[0],[])
    def test_clearance_cannot_return_to_red(self):
        states=score_states([1,7]*7+[2,3,1,7])
        visits,_=extract_visits(states,states)
        self.assertEqual(visits[0]['points'],61)
        self.assertEqual(visits[0]['end_reason'],'score_sequence_ambiguous')
    def test_animated_transition_requires_sustained_strong_support(self):
        import copy
        states=score_states([1,7]*8);s=states[8]
        s['digitEvidence'][0]['confidence']=.8;s['repetitions']=5
        s['crosscheck']['evidence']=[{'confidence':.99}]*2
        raw=copy.deepcopy(states)
        for t in (81,82,83):
            r=copy.deepcopy(s);r['originalTimeS']=t;r['digitEvidence'][0]['confidence']=.99;raw.append(r)
        self.assertEqual(extract_visits(states,raw)[0][0]['points'],64)
        self.assertEqual(extract_visits(states,states)[0],[])


class InventoryTest(unittest.TestCase):
    def test_only_qualifying_and_real_clip_path(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);name='A vs B - 2026 Qualifying';match=root/name
            (match/'games').mkdir(parents=True);(match/'games/frame-0010.mp4').touch()
            (match/'provenance/receipts').mkdir(parents=True)
            (match/'provenance/receipts/frame-0010.json').write_text(json.dumps(dict(frame_number=10,actual_start_seconds=12,output_video_first_pts=.027)))
            row=dict(title=name,match_name=name,segment_id='frame-0010',relative_clip_path='games/frame-0010.mp4',
                     frame_number=10,duration_seconds=300,source='/old/source.mp4',source_sha256='s')
            f=io.StringIO();w=csv.DictWriter(f,fieldnames=row.keys());w.writeheader();w.writerow(row)
            w.writerow(dict(row,title='A vs B - 2026 Final',match_name='no directory needed'))
            jobs=inventory(root,f.getvalue(),root/'model.pt',{})
            self.assertEqual(len(jobs),1);self.assertEqual(jobs[0]['config']['source'],str((match/'games/frame-0010.mp4').resolve()))
            self.assertNotIn('frame_end_evidence',jobs[0]['config'])
    def test_stage_interpreters_and_resources(self):
        stages=collection_stages(4,'/ocr/python',Path('/models'))
        self.assertEqual(next(s for s in stages if s['name']=='ocr')['python'],'/ocr/python')
        self.assertEqual([s['name'] for s in stages if s['resource']=='gpu'],['scout','fine'])

if __name__=='__main__':unittest.main()
