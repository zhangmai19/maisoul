import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from scoreboard import repair_point_total


class ScoreRecoveryTests(unittest.TestCase):
    def test_repeated_extra_digit_can_recover_a_balanced_round(self):
        scores = dict(zip(("self", "right", "across", "left"), (22600, 18400, 361700, 22900)))
        repaired = repair_point_total(None, scores, 0, None, None)
        self.assertEqual(repaired, {**scores, "across": 36100})
        self.assertEqual(sum(repaired.values()), 100000)
        self.assertEqual(scores["across"], 361700)

    def test_ambiguous_corrections_require_independent_ocr(self):
        scores = dict(zip(("self", "right", "across", "left"), (19500, 9500, 30700, 40900)))
        with ThreadPoolExecutor(max_workers=2) as pool, patch("scoreboard.prepare_digits", return_value=None):
            self.assertEqual(repair_point_total(None, scores, 0, None, pool), scores)
            with patch("scoreboard.recognize_digits", return_value=30100):
                self.assertEqual(repair_point_total(None, scores, 0, None, pool), {**scores, "across": 30100})

    def test_existing_riichi_balance_is_left_intact(self):
        scores = dict(zip(("self", "right", "across", "left"), (25000, 24000, 25000, 25000)))
        self.assertEqual(repair_point_total(None, scores, 0, None, None), scores)
