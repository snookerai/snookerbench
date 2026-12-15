import importlib.util
import unittest


class PilotTests(unittest.TestCase):
    def module(self):
        self.assertIsNotNone(importlib.util.find_spec('pilot'), 'YOLO tracking adapter not implemented')
        import pilot
        return pilot

    def test_only_standard_overhead_with_human_override_and_no_replay(self):
        p = self.module()
        state = {'categories': [{'id':'over','name':'标准俯瞰'}, {'id':'replay','name':'回放'}], 'scenes': {
            'a': {'manifest_label':'over'},
            'b': {'manifest_label':'over','human_label':'zoom'},
            'c': {'manifest_label':'zoom','human_label':'over'},
            'd': {'manifest_label':'over','auxiliary_labels':['replay']},
            'e': {'manifest_label':'over','last_source':'human','human_label':None,'final_label':None},
        }}
        manifest=[{'segment_id':x,'kind':'normal','clip_path':x+'.mp4','source_start_frame':0,
                   'source_end_frame_exclusive':25,'frame_count':25} for x in 'abcde']
        self.assertEqual([r['name'] for r in p.select_inputs(state,manifest)], ['a','c'])

    def test_seed_candidates_require_cue_ball_inside_table_and_confidence(self):
        p = self.module()
        boxes=[{'name':n,'confidence':s,'center':[x,50],'xyxy':[x-5,45,x+5,55]}
               for n,s,x in [('red',.99,30),('cue_ball',.8,40),('cue_ball',.1,60),('cue_ball',.9,120)]]
        result=p.cue_candidates(boxes, [[0,0],[100,0],[100,100],[0,100]], .35)
        self.assertEqual(len(result),1)
        self.assertEqual(result[0]['xy'],[40,50])

    def test_multiple_white_candidates_remain_ambiguous(self):
        p = self.module()
        boxes=[{'name':'cue_ball','confidence':.9,'center':[x,50],'xyxy':[x-5,45,x+5,55]} for x in [30,60]]
        self.assertEqual(len(p.cue_candidates(boxes,[[0,0],[100,0],[100,100],[0,100]],.35)),2)


if __name__ == '__main__':
    unittest.main()
