import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inventory import is_match_title


class MatchTitleTest(unittest.TestCase):
    def test_accepts_v_and_vs(self):
        """Would catch the filter that dropped 'A v B' sessions as non-matches."""
        for title in ('Bulcsu Revesz v Craig Steadman - 2026 Qualifying Round 1 (Session 1)',
                      'Neil Robertson vs Pang Junxu - 2026 Round 1 (Session 2)',
                      'Neil Robertson v. Pang Junxu - 2026 Round 1 (Session 1)'):
            with self.subTest(title=title):
                self.assertTrue(is_match_title(title, 2026))

    def test_rejects_non_matches(self):
        for title in ('WINNING INTERVIEW - Mark Allen vs Kyren Wilson - 2026 World Championship',
                      'JUDGEMENT DAY - Day 1 Session 1 - 2026 World Championship',
                      'Ding Junhui vs Alan McManus - 2013 World Championship Round 1',
                      'Kevin Vaughan - 2026 preview'):
            with self.subTest(title=title):
                self.assertFalse(is_match_title(title, 2026))


if __name__ == '__main__':
    unittest.main()
