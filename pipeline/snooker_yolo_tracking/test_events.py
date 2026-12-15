import unittest
import numpy as np
from events import compact_points, classify_shot


def rows(xy, visible=True):
    return [dict(frame_index=i,relative_time_sec=i/25,segment_id='1',model_visible=visible,
                 track_x=x,track_y=y) for i,(x,y) in enumerate(xy)]


class EventTests(unittest.TestCase):
    def test_straight_sample_does_not_become_a_collision(self):
        pts=[dict(x=x,y=100,time_sec=i,frame_index=i*25,kind=k,turn_angle_deg=None)
             for i,(x,k) in enumerate([(100,'stationary_start'),(300,'path_sample'),(500,'rest_end')])]
        result,_=compact_points(pts,1920,1080)
        self.assertEqual(len(result),2)

    def test_already_moving_is_not_complete_shot(self):
        r=rows([(100+5*i,100) for i in range(40)]+[(295,100)]*25)
        s=dict(start_frame=0,end_frame=40)
        result=classify_shot(s,r,1920,1080)
        self.assertEqual(result['classification'],'review_only_motion')
        self.assertIn('no_visible_stationary_start',result['reasons'])

    def test_visible_rest_motion_rest_is_complete(self):
        r=rows([(100,100)]*25+[(100+5*i,100) for i in range(40)]+[(295,100)]*25)
        result=classify_shot(dict(start_frame=24,end_frame=65),r,1920,1080)
        self.assertEqual(result['classification'],'complete_shot_candidate')

    def test_invisible_stationarity_does_not_prove_rest(self):
        r=rows([(100,100)]*25+[(100+5*i,100) for i in range(40)]+[(295,100)]*25)
        for v in r[:25]: v['model_visible']=False
        self.assertIn('no_visible_stationary_start',classify_shot(dict(start_frame=24,end_frame=65),r,1920,1080)['reasons'])

    def test_one_rail_event_and_no_fabricated_midpoints(self):
        pts=[dict(name=f'p{i}',x=x,y=y,time_sec=t,frame_index=round(t*25),turn_angle_deg=a)
             for i,(x,y,t,a) in enumerate([(100,100,0,None),(102,102,.2,150),(450,960,1,40),(480,980,1.12,60),(520,940,1.28,7),(800,300,3,None)])]
        poly=np.array([[0,0],[1000,0],[1000,1000],[0,1000]])
        result,discarded=compact_points(pts,1920,1080,poly)
        self.assertEqual(len(result),3)
        self.assertEqual(result[1]['merged_source_frames'],[25,28])
        self.assertIn(5,discarded)

    def test_different_rails_not_merged(self):
        pts=[dict(x=x,y=y,time_sec=t,frame_index=round(t*25),turn_angle_deg=a)
             for x,y,t,a in [(500,500,0,None),(980,900,1,90),(900,980,1.2,90),(500,500,2,None)]]
        result,_=compact_points(pts,1920,1080,[[0,0],[1000,0],[1000,1000],[0,1000]])
        self.assertEqual(len(result),4)


if __name__=='__main__': unittest.main()
