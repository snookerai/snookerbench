import unittest
from timing import departure_interval


def row(t,x,conf=.8):
    return dict(time_s=t,balls=[dict(colour='cue_ball',pixel=[x,10],confidence=conf)])


class TimingTest(unittest.TestCase):
    def test_missing_frames_widen_interval_not_delayed_onset(self):
        rows=[row(0,10),row(.04,10),row(.08,10),row(.12,10),
              row(.20,40,.3),row(.24,50,.28),row(.52,60),row(.56,65)]
        result=departure_interval(rows,0,.54)
        self.assertEqual((result['lower_s'],result['upper_s']),(.12,.20))

    def test_stationary_jitter_is_not_departure(self):
        rows=[row(i*.04,10+(i%2)) for i in range(30)]
        self.assertIsNone(departure_interval(rows,0,.5))

    def test_transient_detection_outlier_is_rejected(self):
        rows=[row(i*.04,40 if i==7 else 10) for i in range(30)]
        self.assertIsNone(departure_interval(rows,0,.5))

    def test_camera_change_cannot_be_departure_evidence(self):
        rows=[row(i*.04,10) for i in range(5)]
        rows.append(dict(time_s=.20,balls=[],view_eligible=False))
        rows.extend(row(.24+i*.04,40+i*10) for i in range(5))
        self.assertIsNone(departure_interval(rows,0,.4))


if __name__=='__main__':unittest.main()
