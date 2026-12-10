import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from meld_reader import Tile, allowed_orientations, valid_meld_prefix
from scoreboard import repair_point_total
from table_reader import enforce_unique_red_fives


class ScoreRecoveryTests(unittest.TestCase):
    def test_repeated_extra_digit_can_recover_a_balanced_round(self):
        scores = dict(zip(("self", "right", "across", "left"), (22600, 18400, 361700, 22900)))
        repaired = repair_point_total(None, scores, 0, None, None)
        self.assertEqual(repaired, {**scores, "across": 36100})
        self.assertEqual(sum(repaired.values()), 100000)
        self.assertEqual(scores["across"], 361700)

    def test_out_of_range_multi_digit_garble_recovers_via_point_conservation(self):
        scores = dict(zip(("self", "right", "across", "left"), (28900, 25000, 217400, 25000)))
        repaired = repair_point_total(None, scores, 0, None, None)
        self.assertEqual(repaired, {**scores, "across": 21100})
        self.assertEqual(sum(repaired.values()), 100000)

    def test_two_out_of_range_scores_are_never_fabricated(self):
        scores = dict(zip(("self", "right", "across", "left"), (28900, 250000, 217400, 25000)))
        self.assertEqual(repair_point_total(None, scores, 0, None, None), scores)

    def test_partial_zero_score_ocr_recovers_via_point_conservation(self):
        scores1 = dict(zip(("self", "right", "across", "left"), (0, 14000, 31600, 40900)))
        self.assertEqual(repair_point_total(None, scores1, 0, None, None), {**scores1, "self": 13500})
        scores2 = dict(zip(("self", "right", "across", "left"), (30400, 0, 26800, 30300)))
        self.assertEqual(repair_point_total(None, scores2, 1, None, None), {**scores2, "right": 11500})
        # A genuine 0-point score is already balanced and must remain untouched.
        balanced = dict(zip(("self", "right", "across", "left"), (0, 35000, 35000, 30000)))
        self.assertEqual(repair_point_total(None, balanced, 0, None, None), balanced)

    def test_ambiguous_corrections_require_independent_ocr(self):
        scores = dict(zip(("self", "right", "across", "left"), (19500, 9500, 30700, 40900)))
        with ThreadPoolExecutor(max_workers=2) as pool, patch("scoreboard.prepare_digits", return_value=None):
            self.assertEqual(repair_point_total(None, scores, 0, None, pool), scores)
            with patch("scoreboard.recognize_digits", return_value=30100):
                self.assertEqual(repair_point_total(None, scores, 0, None, pool), {**scores, "across": 30100})

    def test_existing_riichi_balance_is_left_intact(self):
        scores = dict(zip(("self", "right", "across", "left"), (25000, 24000, 25000, 25000)))
        self.assertEqual(repair_point_total(None, scores, 0, None, None), scores)

    def test_unique_red_five_conservation_demotes_duplicate_river_red(self):
        result = {
            "hand": ["5pr", "1m"],
            "drawn": None,
            "dora_indicators": ["5sr"],
            "melds": {"self": [], "right": [], "across": [], "left": []},
            "rivers": {
                "self": [{"pai": "5pr", "riichi": False}, {"pai": "5mr", "riichi": False}],
                "right": [{"pai": "5sr", "riichi": False}],
                "across": [],
                "left": [],
            },
        }
        enforce_unique_red_fives(result)
        self.assertEqual([item["pai"] for item in result["rivers"]["self"]], ["5p", "5mr"])
        self.assertEqual([item["pai"] for item in result["rivers"]["right"]], ["5s"])

    def test_meld_grammar_prunes_invalid_prefixes_and_orientations(self):
        def tile(code, sideways=False):
            return Tile(code, 0, 56, 70, 60, 0.0, sideways)

        # Chi must place its sideways tile on the far left (index 0) and cannot extend to 4 tiles.
        self.assertEqual(allowed_orientations([tile("5m"), tile("6m")]), (True,))
        self.assertTrue(valid_meld_prefix(tile("4m", True), [tile("5m"), tile("6m")]))
        self.assertFalse(valid_meld_prefix(tile("4m", False), [tile("5m"), tile("6m")]))
        self.assertFalse(valid_meld_prefix(tile("2m", True), [tile("5m"), tile("6m")]))
        self.assertEqual(allowed_orientations([tile("4m", True), tile("5m"), tile("6m")]), ())
        # Honors cannot form sequences.
        self.assertFalse(valid_meld_prefix(tile("S"), [tile("E")]))
        self.assertTrue(valid_meld_prefix(tile("E", True), [tile("E")]))
        # At most one red five per meld.
        self.assertFalse(valid_meld_prefix(tile("5mr", True), [tile("5mr")]))
        # Ankan right-to-left: back -> X -> X -> back (all upright).
        self.assertEqual(allowed_orientations([tile("back")]), (False,))
        self.assertEqual(allowed_orientations([tile("3p"), tile("3p"), tile("back")]), (False,))
        self.assertTrue(valid_meld_prefix(tile("back"), [tile("3p"), tile("3p"), tile("back")]))
        self.assertFalse(valid_meld_prefix(tile("3p"), [tile("3p"), tile("3p"), tile("back")]))
