import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from meld_reader import CachedStrip, MeldReader, StripReading, Tile, allowed_orientations, valid_meld_prefix
from scoreboard import repair_point_total
from table_reader import enforce_unique_red_fives, is_west_wind_symbol, reconcile_wall_and_rivers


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

    def test_wall_conservation_repairs_digit_drop_without_overwriting_on_truncated_river(self):
        def sample_result(wall, river_total, *, unread=False):
            per_seat = river_total // 4
            extra = river_total % 4
            tiles = [{"pai": "1m", "riichi": False}] * per_seat
            rivers = {
                "self": list(tiles) + ([{"pai": None if unread else "2m", "riichi": False}] if extra > 0 else []),
                "right": list(tiles) + ([{"pai": "3m", "riichi": False}] if extra > 1 else []),
                "across": list(tiles) + ([{"pai": "4m", "riichi": False}] if extra > 2 else []),
                "left": list(tiles),
            }
            return {
                "hand": ["1p"] * 13,
                "drawn_slot": False,
                "drawn": None,
                "dora_indicators": ["5s"],
                "melds": {"self": [], "right": [], "across": [], "left": []},
                "closed_tile_counts": {"self": 13, "right": 13, "across": 13, "left": 13},
                "rivers": rivers,
                "scores": {"self": 25000, "right": 25000, "across": 25000, "left": 25000},
                "riichi_sticks": 0,
                "remaining_tiles": wall,
            }

        # Digit-dropped wall (42 -> 2) repairs cleanly even with an unread tile when within previous_wall.
        dropped = sample_result(wall=2, river_total=28, unread=True)
        pop, mismatch = reconcile_wall_and_rivers(dropped, previous_wall=43)
        self.assertTrue(pop)
        self.assertFalse(mismatch)
        self.assertEqual(dropped["remaining_tiles"], 42)

        # Truncated river during banner (true wall=34, occluded river implies 43) must NOT overwrite wall upward.
        occluded = sample_result(wall=34, river_total=27)
        pop, mismatch = reconcile_wall_and_rivers(occluded, previous_wall=35)
        self.assertTrue(pop)
        self.assertTrue(mismatch)
        self.assertEqual(occluded["remaining_tiles"], 34)

        # Late-game truncated river (true wall=5, occluded river implies 23) must NOT overwrite wall upward.
        late_occluded = sample_result(wall=5, river_total=47)
        pop, mismatch = reconcile_wall_and_rivers(late_occluded, previous_wall=8)
        self.assertTrue(pop)
        self.assertTrue(mismatch)
        self.assertEqual(late_occluded["remaining_tiles"], 5)

    def test_truncated_sub_thousand_score_requires_ocr_confirmation(self):
        scores = dict(zip(("self", "right", "across", "left"), (700, 15100, 46200, 10500)))
        # Without image/pool or unconfirmed OCR, never fabricate.
        self.assertEqual(repair_point_total(None, scores, 0, None, None), scores)
        with ThreadPoolExecutor(max_workers=1) as pool, patch("scoreboard.prepare_digits", return_value=None):
            with patch("scoreboard.recognize_digits", return_value=700):
                self.assertEqual(repair_point_total(object(), scores, 0, "tesseract", pool), scores)
            with patch("scoreboard.recognize_digits", return_value=28200):
                self.assertEqual(
                    repair_point_total(object(), scores, 0, "tesseract", pool),
                    {**scores, "self": 28200},
                )

    def test_west_wind_symbol_detects_closed_box_and_rejects_open_bottom(self):
        import numpy as np

        west = np.zeros((48, 32), dtype=np.float32)
        west[1:7, 2:30] = 1.0       # top bar
        west[16:46, 3:8] = 1.0      # left wall
        west[16:46, 24:29] = 1.0    # right wall
        west[41:47, 3:29] = 1.0     # closed bottom bar
        west[7:30, 12:15] = 1.0     # inner strokes
        west[7:30, 18:21] = 1.0
        self.assertTrue(is_west_wind_symbol(west))

        open_bottom = west.copy()
        open_bottom[40:, :] = 0.0
        open_bottom[40:, 14:18] = 1.0
        self.assertFalse(is_west_wind_symbol(open_bottom))
        self.assertFalse(is_west_wind_symbol(None))

    def test_provisional_ghost_meld_cache_is_replaced_by_confirmed_count(self):
        from concurrent.futures import Future
        from PIL import Image

        reader = object.__new__(MeldReader)
        reader.cache = {}
        strip = Image.new("RGB", (600, 180), (0, 0, 0))
        ankan = [{"type": "ankan", "tiles": ["1m", "1m", "1m", "1m"]}]
        ghost = [*ankan, {"type": "daiminkan", "tiles": ["P", "P", "P", "P"], "called": "P", "called_idx": 0, "from": "self"}]

        # Frame 1 (animation, expected=None): hallucinates 2 melds -> cached provisionally (confirmed=False).
        f1 = Future()
        f1.set_result(StripReading(ghost, ()))
        res1 = reader.finish_read(({"self": [], "across": [], "left": []}, {"right": (strip, b"p1", None, f1)}))
        self.assertEqual(len(res1["right"]), 2)
        self.assertFalse(reader.cache["right"].confirmed)

        # Frame 2 (stable, expected=1): reads true 1 meld -> MUST replace provisional ghost cache.
        f2 = Future()
        f2.set_result(StripReading(ankan, ()))
        res2 = reader.finish_read(({"self": [], "across": [], "left": []}, {"right": (strip, b"p2", 1, f2)}))
        self.assertEqual(res2["right"], ankan)
        self.assertTrue(reader.cache["right"].confirmed)

        # Frame 3 (transient blur, expected=None, reads 0): confirmed 1-meld cache IS preserved.
        f3 = Future()
        f3.set_result(StripReading([], ()))
        res3 = reader.finish_read(({"self": [], "across": [], "left": []}, {"right": (strip, b"p3", None, f3)}))
        self.assertEqual(res3["right"], ankan)
