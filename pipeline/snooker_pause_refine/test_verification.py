import unittest
from verify_run import live_observations


class VerificationTests(unittest.TestCase):
    def test_intervening_5s_live_observation_cannot_be_hidden_by_15s_sampling(self):
        rows=[dict(seconds=t,table_visible=t==20,points_left=42 if t==20 else None,points_right=0) for t in range(0,121,5)]
        core=dict(start_seconds=5,end_seconds=115)
        self.assertFalse(live_observations(rows[::3],core))
        self.assertEqual(live_observations(rows,core),[20])


if __name__=='__main__':unittest.main()
