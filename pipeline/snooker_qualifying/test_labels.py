import unittest
from labels import link_next_colours, validate_shots


class LabelsTest(unittest.TestCase):
    def red(self):return dict(id='r',visit_id='v',ball_class='red')
    def colour(self,**extra):
        return dict(id='c',visit_id='v',ball_class='colour',target_colour='black',
                    target_evidence_status='observed',adjacency_verified=True,**extra)

    def test_observed_adjacent_colour(self):
        a=link_next_colours([self.red(),self.colour()])[0]
        self.assertEqual(a['next_colour_after_red'],'black')

    def test_score_only_colour_not_ground_truth(self):
        b=self.colour();b['target_evidence_status']='score_only'
        self.assertIsNone(link_next_colours([self.red(),b])[0]['next_colour_after_red'])

    def test_gap_does_not_link(self):
        b=self.colour();b['adjacency_verified']=False
        self.assertIsNone(link_next_colours([self.red(),b])[0]['next_shot_id'])

    def test_no_cross_visit_link(self):
        b=self.colour();b['visit_id']='v2'
        self.assertIsNone(link_next_colours([self.red(),b])[0]['next_colour_after_red'])

    def test_terminal_red(self):
        self.assertEqual(link_next_colours([self.red()])[0]['next_colour_status'],'end_of_observed_visit')

    def test_future_input_rejected(self):
        s=dict(id='s',pre_image_time_s=10.,strike_time_s=9.)
        self.assertIn(('s','future_input'),validate_shots([s]))


if __name__=='__main__':unittest.main()
