import sys
import tempfile
import unittest
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pause_rules import visual

FIXTURES = Path(__file__).parent / 'fixtures'


class VisualTests(unittest.TestCase):
    def test_statistics_card_does_not_hide_arena_pause_evidence(self):
        for name in ('stats-neil', 'stats-higgins-ronnie', 'stats-higgins-murphy'):
            with self.subTest(name=name):
                result = visual(FIXTURES / (name + '.png'))
                self.assertTrue(result['arena_pause'])
                self.assertTrue(result.get('statistics_overlay'))

    def test_statistics_card_over_live_green_table_is_not_arena_pause(self):
        image = cv2.imread(str(FIXTURES / 'stats-neil.png'))
        # Preserve the real card, replace both exposed background strips with
        # green table. A gold/white card alone must never prove a pause.
        image[:, :48] = (0, 140, 0)
        image[:, 272:] = (0, 140, 0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'card-over-green.png'
            cv2.imwrite(str(path), image)
            result = visual(path)
        self.assertFalse(result['arena_pause'])
        self.assertFalse(result.get('statistics_overlay'))

    def test_real_opening_play_is_not_a_statistics_or_arena_pause(self):
        for name in ('live-start-0', 'live-start-1'):
            with self.subTest(name=name):
                result = visual(FIXTURES / (name + '.png'))
                self.assertFalse(result['arena_pause'])
                self.assertFalse(result.get('statistics_overlay'))

    def test_player_and_crowd_are_not_statistics_cards(self):
        # Legacy color evidence can still be ambiguous; it must not acquire
        # the stronger, geometric statistics-overlay evidence by this fix.
        for name in ('player-selby', 'crowd-final'):
            with self.subTest(name=name):
                self.assertFalse(visual(FIXTURES / (name + '.png')).get('statistics_overlay'))

    def test_dark_player_and_crowd_without_arena_table_are_not_pause_evidence(self):
        for name in ('player-selby', 'crowd-final'):
            with self.subTest(name=name):
                self.assertFalse(visual(FIXTURES / (name + '.png'))['arena_pause'])

    def test_existing_arena_without_card_still_passes(self):
        result = visual(FIXTURES / 'arena-final.png')
        self.assertTrue(result['arena_pause'])
        self.assertFalse(result.get('statistics_overlay'))
