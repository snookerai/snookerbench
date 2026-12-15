import importlib.util
import unittest


class ReviewTests(unittest.TestCase):
    def test_occluded_short_return_is_review_only_not_confirmed_shot(self):
        self.assertIsNotNone(importlib.util.find_spec('assess'))
        from assess import flags
        s=dict(start_time_sec=5.12,end_time_sec=5.92,trajectory_frames=21,model_estimated_frames=15,
               p1_has_preceding_rest=True,ends_at_rest=True,
               points=[{'x':1365,'y':710},{'x':1332,'y':713},{'x':1360,'y':712}])
        self.assertIn('suspected_occlusion_excursion',flags(s,1920,1080))
        s.update(model_estimated_frames=0,end_time_sec=9)
        self.assertNotIn('suspected_occlusion_excursion',flags(s,1920,1080))


if __name__=='__main__': unittest.main()
