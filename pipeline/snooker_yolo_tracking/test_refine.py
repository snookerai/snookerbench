import importlib.util
from pathlib import Path
import tempfile
import unittest


class EvidenceTests(unittest.TestCase):
    def module(self):
        self.assertIsNotNone(importlib.util.find_spec('refine'), 'Sequential evidence reader missing')
        import refine
        return refine

    def test_evidence_frames_use_sequential_frame_numbers(self):
        m=self.module()
        import cv2
        import numpy as np
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'test.avi'
            writer=cv2.VideoWriter(str(p),cv2.VideoWriter_fourcc(*'FFV1'),25,(64,48))
            self.assertTrue(writer.isOpened())
            for i in range(40): writer.write(np.full((48,64,3),i,dtype=np.uint8))
            writer.release()
            frames=m.read_requested_frames(p,[32,0,34,32])
            self.assertEqual(set(frames),{0,32,34})
            for k,v in frames.items(): self.assertEqual(int(v[20,20,0]),k)
            with self.assertRaises(ValueError): m.read_requested_frames(p,[41])

    def test_near_turns_keep_original_evidence_and_endpoints(self):
        m=self.module()
        pts=[dict(name=f'p{i+1}',x=x,y=y,time_sec=t,frame_index=round(t*25),turn_angle_deg=a)
             for i,(x,y,t,a) in enumerate([(0,0,0,None),(50,50,1,30),(51,51,1.08,80),(0,100,2,None)])]
        result=m.consolidate(pts,1920,1080)
        self.assertEqual(len(result),3)
        self.assertEqual([p['name'] for p in result],['p1','p2','p3'])
        self.assertEqual(result[1]['merged_source_frames'],[25,27])
        self.assertEqual(result[0]['frame_index'],0)
        self.assertEqual(result[-1]['frame_index'],50)


if __name__=='__main__': unittest.main()
