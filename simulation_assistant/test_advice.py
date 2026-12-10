"""Regression coverage for reaction prompts and sticky decisions."""

import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from advice import AdviceSession, format_options
from round_tracker import SEATS, reconcile
from snapshot_advice import snapshot_discards, snapshot_reactions

ROOT = Path(os.getenv("MAISOUL_DATA", Path(__file__).resolve().parent.parent / "data"))


def candidate(kind, label, probability, tile=None, consumed=()):
    return {"label": label, "prob": probability,
            "mjai": {"type": kind, "pai": tile, "consumed": list(consumed)}}


def choices(history):
    event = history[-1]
    if event["type"] == "dahai" and event["actor"] != 0:
        tile = event["pai"]
        claim = (candidate("pon", "碰", 82, tile, [tile]*2) if tile == "F" else
                 candidate("chi", "吃", 82, tile, ["7s", "8s"]))
        return [claim, candidate("none", "跳过", 18)]
    return [candidate("dahai", "切 九万", 100, "9m")]


def gap_opening(hand):
    empty = {seat: [] for seat in SEATS}
    return {"status": "visible", "source_hwnd": 1, "round": "东1局", "honba": 0,
            "dealer": "self", "remaining_tiles": 70, "riichi_sticks": 0,
            "scores": dict.fromkeys(SEATS, 25000), "dora_indicators": ["1s"],
            "hand": hand, "rivers": empty, "melds": empty}


def rivers(*rows):
    return {seat: [{"pai": tile, "riichi": False} for tile in tiles.split()]
            for seat, tiles in zip(SEATS, rows)}


class AdviceTests(unittest.TestCase):
    def test_corrected_river_reuses_recent_position_and_restores_model_advice(self):
        hand = "1m 2m 3m 4m 6m 7p 8p 1s 2s 4s F F C".split()
        opening = gap_opening(hand)
        session = AdviceSession(choices, {})
        session.update(opening)
        session.update({**opening, "remaining_tiles": 69, "drawn": "9m", "active_seat": "self"})
        session.update({**opening, "remaining_tiles": 69, "rivers": rivers("9m", "", "", "")})
        session.update({**opening, "remaining_tiles": 68, "rivers": rivers("9m", "6p", "", "")})
        before_error = session.tracker.position
        session.update({**opening, "remaining_tiles": 67, "rivers": rivers("9m", "6p", "7s", "")})
        with patch("round_tracker.reconcile", wraps=reconcile) as search:
            session.update({**opening, "remaining_tiles": 67, "rivers": rivers("9m", "6p", "8s", "")})
        self.assertTrue(session.tracker.synchronized)
        self.assertEqual(session.tracker.position.rivers[2], (("8s", False),))
        self.assertEqual(search.call_args.args[0], before_error)
        self.assertNotEqual(before_error, session.tracker.opening[0])
        status, options = session.update({**opening, "remaining_tiles": 65, "active_seat": "self", "drawn": "9m",
                                          "rivers": rivers("9m", "6p", "8s", "7s")})
        self.assertEqual(status, "你的出牌回合")
        self.assertIn("prob", options[0])

    def test_unchanged_table_can_reuse_the_round_and_dealer_during_ocr_gaps(self):
        hand = "1m 2m 3m 4m 6m 7p 8p 1s 2s 4s F F C".split()
        opening = {**gap_opening(hand), "dealer": "left"}
        session = AdviceSession(choices, {})
        session.update(opening)
        left_throw = {**opening, "remaining_tiles": 69, "rivers": rivers("", "", "", "1p")}
        session.update(left_throw)
        status, options = session.update({**left_throw, "round": None, "kyoku": 1, "dealer": None,
                                          "remaining_tiles": 68, "drawn": "9m"})
        self.assertEqual(status, "你的出牌回合")
        self.assertIn("prob", options[0])
        self.assertEqual(session.tracker.key, ("东1局", 0, 3))

    def test_single_score_ocr_error_does_not_break_the_round(self):
        hand = "1m 2m 3m 4m 6m 7p 8p 1s 2s 4s F F C".split()
        opening = gap_opening(hand)
        session = AdviceSession(choices, {})
        session.update(opening)
        current = {**opening, "status": "inconclusive", "checks": ["score_and_riichi_stick_total_conflict"],
                   "scores": {**opening["scores"], "left": 25900}, "riichi_sticks_ocr": 0,
                   "drawn": "9m", "remaining_tiles": 69, "active_seat": "self"}
        status, options = session.update(current)
        self.assertEqual(status, "你的出牌回合")
        self.assertIn("prob", options[0])
        self.assertFalse(session.tracker.inferred_history)
        self.assertEqual(session.tracker.position.scores, (25000,) * 4)

    def test_several_score_and_pot_errors_keep_the_verified_ledger(self):
        hand = "1m 2m 3m 4m 6m 7p 8p 1s 2s 4s F F C".split()
        opening = gap_opening(hand)
        session = AdviceSession(choices, {})
        session.update(opening)
        current = {**opening, "status": "inconclusive", "checks": ["score_and_riichi_stick_total_conflict"],
                   "scores": {**opening["scores"], "left": 25900, "across": 2700},
                   "riichi_sticks": 6, "riichi_sticks_ocr": 6, "drawn": "9m",
                   "remaining_tiles": 69, "active_seat": "self"}
        status, options = session.update(current)
        self.assertEqual(status, "你的出牌回合")
        self.assertIn("prob", options[0])
        self.assertEqual(session.tracker.position.scores, (25000,) * 4)
        self.assertEqual(session.tracker.position.sticks, 0)

    def test_missing_honba_is_corrected_without_losing_the_opening(self):
        hand = "1m 2m 3m 4m 6m 7p 8p 1s 2s 4s F F C".split()
        session = AdviceSession(choices, {})
        opening = {**gap_opening(hand), "round": "南3局", "honba": None}
        session.update(opening)
        current = {**opening, "remaining_tiles": 69, "active_seat": "self", "drawn": "9m"}
        self.assertEqual(session.update(current)[0], "你的出牌回合")
        self.assertTrue(session.tracker.honba_provisional)
        self.assertTrue(session.tracker.inferred_history)

        self.assertEqual(session.update({**current, "honba": 4})[0], "你的出牌回合")
        self.assertIsNone(session.tracker.observe(current))
        self.assertEqual(session.tracker.history[1]["honba"], 4)
        self.assertEqual(session.tracker.history[-1]["pai"], "9m")
        self.assertFalse(session.tracker.inferred_history)

    def test_first_frame_with_fourteen_sorted_tiles_can_start_the_model(self):
        hand = "1m 2m 3m 4m 6m 7p 8p 1s 2s 4s F F C".split()
        opening = gap_opening(hand)
        session = AdviceSession(choices, {})
        drawn = {**opening, "remaining_tiles": 69, "active_seat": None, "hand": [*hand, "9m"]}
        status, options = session.update(drawn)
        self.assertEqual(status, "你的出牌回合")
        self.assertIn("prob", options[0])
        self.assertTrue(session.tracker.inferred_history)
        session.update({**opening, "remaining_tiles": 69, "drawn": "F", "hand": [*hand[:-2], "9m", "C"]})
        self.assertEqual(session.tracker.history[-1]["pai"], "F")

    def test_previously_confirmed_river_tile_survives_a_later_unread_crop(self):
        hand = "1m 2m 3m 4m 6m 7p 8p 1s 2s 4s F F C".split()
        opening = {**gap_opening(hand), "dealer": "left"}
        session = AdviceSession(choices, {})
        session.update(opening)
        session.update({**opening, "remaining_tiles": 69, "rivers": rivers("", "", "", "F")})
        unread = {**opening, "status": "inconclusive", "checks": ["unread_tiles"], "remaining_tiles": 68,
                  "drawn": "9m", "active_seat": "self",
                  "rivers": {**opening["rivers"], "left": [{"pai": None, "riichi": False}]}}
        self.assertEqual(session.update(unread)[0], "你的出牌回合")
        self.assertEqual(session.tracker.position.rivers[3], (("F", False),))
        self.assertFalse(session.tracker.inferred_history)

    def test_special_options_have_their_own_rows(self):
        discards = [candidate("dahai", f"切 {n}万", 15, f"{n}m") for n in range(1, 6)]
        extras = [candidate("reach", "立直", 1), candidate("ankan", "杠", 0, consumed=["F"] * 4),
                  candidate("kakan", "杠", 0, "5pr", ["5p"] * 3)]
        options = format_options(discards + extras, "discard", {"F": "发", "5pr": "赤五筒"})
        self.assertEqual([item["label"] for item in options],
                         ["切 1万", "切 2万", "切 3万", "立直", "暗杠 发", "加杠 赤五筒"])

        reactions = [candidate("pon", "碰", 92, "5m"), candidate("none", "跳过", 4),
                     candidate("chi", "吃", 3, "5m", ["4m", "6m"]), candidate("daiminkan", "杠", 1, "5m")]
        self.assertEqual([item["label"] for item in format_options(reactions, "reaction", {})],
                         ["碰 5m", "跳过", "吃 4m、5m、6m", "杠 5m"])

    def test_reaction_choices_when_scoreboard_is_unreadable(self):
        hand = "1m 2m 3m 3m 3m 4m 5m 2p 3p 4p 6s E E".split()
        opening = gap_opening(hand)
        names = {tile: tile for tile in hand}
        session = AdviceSession(choices, names, lambda reading: snapshot_reactions(reading, names))
        reading = {**opening, "status": "inconclusive", "reaction_prompt": True, "active_seat": "left",
                   "remaining_tiles": 68, "rivers": rivers("", "", "", "3m")}
        status, options = session.update(reading)
        self.assertEqual(status, "副露选择")
        self.assertTrue(session.snapshot_active)
        self.assertEqual({option["label"] for option in options},
                         {"吃 1m、2m、3m", "吃 2m、3m、4m", "吃 3m、4m、5m", "碰 3m", "杠 3m", "跳过"})

    def test_opponent_riichi_survives_missed_sideways_tile(self):
        hand = "1m 2m 3m 4m 6m 7p 8p 1s 2s 4s F F C".split()
        opening = {**gap_opening(hand), "dealer": "left"}
        session = AdviceSession(choices, {})
        session.update(opening)
        session.update({**opening, "remaining_tiles": 69, "active_seat": "left"})
        waiting_flag = {**opening, "remaining_tiles": 69, "rivers": rivers("", "", "", "9p"),
                        "scores": {**opening["scores"], "left": 24000}, "riichi_sticks": 1}
        session.update(waiting_flag)
        self.assertEqual(session.opponent_riichi, ["left"])
        self.assertTrue(session.tracker.synchronized)
        self.assertEqual([event["type"] for event in session.tracker.history[-3:]],
                         ["reach", "dahai", "reach_accepted"])
        session.update(waiting_flag)
        self.assertEqual(session.opponent_riichi, ["left"])
        session.update({**opening, "round": "东2局"})
        self.assertFalse(session.opponent_riichi)

    def test_sideways_read_without_a_payment_or_stick_does_not_mark_riichi(self):
        hand = "1m 2m 3m 4m 6m 7p 8p 1s 2s 4s F F C".split()
        opening = {**gap_opening(hand), "dealer": "left", "riichi_sticks": 1}
        session = AdviceSession(choices, {})
        session.update(opening)
        sideways = rivers("", "", "", "9p")
        sideways["left"][0]["riichi"] = True
        reading = {**opening, "remaining_tiles": 69, "rivers": sideways, "riichi": {"left": True},
                   "riichi_stick_seats": []}
        for _ in range(3):
            session.update(reading)
        self.assertFalse(session.opponent_riichi)
        self.assertFalse(any(event["type"] == "reach" for event in session.tracker.history))
        session.update({**reading, "riichi_sticks": 2, "riichi_sticks_ocr": 1,
                        "scores": {**reading["scores"], "left": 24000}})
        self.assertFalse(session.opponent_riichi)

    def test_blurry_frame_and_deterministic_wall_recovery_do_not_mark_inferred_history(self):
        hand = "1m 2m 3m 4m 6m 7p 8p 1s 2s 4s F F C".split()
        opening = gap_opening(hand)
        session = AdviceSession(choices, {})
        session.update(opening)
        session.update({"status": "waiting", "message": "等待画面"})
        status, options = session.update({**opening, "remaining_tiles": 61, "drawn": "9m", "active_seat": "self"})
        self.assertEqual(status, "你的出牌回合")
        self.assertTrue(options)
        self.assertEqual(session.tracker.position.remaining, 69)
        self.assertFalse(session.tracker.inferred_history)

    def test_model_reaction_probabilities_do_not_depend_on_the_skip_button(self):
        hand = "1m 2m 3m 4m 6m 7p 8p 1s 2s 4s F F C".split()
        opening = {**gap_opening(hand), "dealer": "left"}
        session = AdviceSession(choices, {"F": "发"})
        session.update(opening)
        status, options = session.update({**opening, "remaining_tiles": 69, "reaction_prompt": False,
                                          "rivers": rivers("", "", "", "F")})
        self.assertEqual(status, "副露选择")
        self.assertEqual(options, [{"label": "碰 发", "prob": 82}, {"label": "跳过", "prob": 18}])

    def test_hold_confirmed_decisions_until_an_action_advances(self):
        hand = "1m 2m 3m 4m 6m 7p 8p 1s 2s 4s F F C".split()
        empty = {seat: [] for seat in SEATS}
        opening = {"status": "visible", "round": "东1局", "honba": 0,
                   "dealer": "left", "remaining_tiles": 70, "riichi_sticks": 0,
                   "scores": dict.fromkeys(SEATS, 25000), "dora_indicators": ["1s"],
                   "hand": hand, "rivers": empty, "melds": empty}
        advice = AdviceSession(choices, {"7s": "七索", "8s": "八索", "9p": "九筒"})
        self.assertEqual(advice.update(opening)[1], [])

        left_throw = {**opening, "remaining_tiles": 69, "reaction_prompt": True,
                      "rivers": {**empty, "left": [{"pai": "9p", "riichi": False}]}}
        status, reaction = advice.update(left_throw)
        self.assertEqual(status, "副露选择")
        self.assertEqual(len(reaction), 2)
        self.assertEqual(advice.update({**left_throw, "reaction_prompt": False})[1], reaction)

        called = {**opening, "remaining_tiles": 69, "active_seat": "self",
                  "hand": [tile for tile in hand if tile not in {"7p", "8p"}],
                  "melds": {**empty, "self": [{"type": "chi", "tiles": ["9p", "7p", "8p"],
                                              "from": "left", "called_idx": 0}]}}
        status, discards = advice.update(called)
        self.assertEqual(status, "你的出牌回合")
        for _ in range(5):
            self.assertEqual(advice.update({"status": "inconclusive"})[1], discards)

        after_discard = {**called, "hand": [tile for tile in called["hand"] if tile != "C"],
                         "rivers": {**empty, "self": [{"pai": "C", "riichi": False}]}}
        self.assertEqual(advice.update(after_discard)[1], [])

    def test_reaction_and_temporary_obscuration(self):
        frames = ROOT / "live-recognition-sample" / "edge-mgzk0xz7" / "offline-readings.jsonl"
        if not frames.is_file():
            self.skipTest("Set MAISOUL_DATA to the workspace containing the recorded frames.")
        with frames.open(encoding="utf-8") as source:
            rows = [json.loads(line) for line in source]
        opening = {**rows[0], "rivers": {seat: [] for seat in SEATS}, "remaining_tiles": 70, "active_seat": None}
        advice = AdviceSession(choices, {"F": "发", "7s": "七索", "8s": "八索", "9s": "九索"})
        advice.update(opening)
        advice.update(rows[0])
        status, shown = advice.update(rows[1])
        self.assertEqual(status, "你的出牌回合")
        history = advice.tracker.history
        for _ in range(5):
            self.assertEqual(advice.update({"status": "inconclusive"})[1], shown)
        for _ in range(60):
            self.assertEqual(advice.update({"status": "waiting", "message": "等待牌面"})[1], shown)
        self.assertEqual(advice.tracker.history, history)

        self.assertEqual(advice.update(rows[8])[1], [])
        status, shown = advice.update({**rows[11], "reaction_prompt": True})
        self.assertEqual(status, "副露选择")
        self.assertEqual([option["label"] for option in shown], ["碰 发", "跳过"])
        self.assertEqual(advice.update(rows[11])[1], shown)  # Prompt briefly missed.
        self.assertEqual(advice.update(rows[14])[1], [])

        status, shown = advice.update({**rows[15], "reaction_prompt": True})
        self.assertEqual(status, "副露选择")
        self.assertEqual([option["label"] for option in shown], ["吃 七索、八索、九索", "跳过"])
        self.assertEqual(advice.update(rows[18])[1], shown)  # Call animation.
        status, shown = advice.update(rows[19])
        self.assertEqual(status, "你的出牌回合")
        self.assertEqual([option["label"] for option in shown], ["切 九万"])

    def test_resume_after_more_than_two_unseen_turns_without_calls(self):
        hand = "1m 2m 3m 4m 6m 7p 8p 1s 2s 4s F F C".split()
        opening = gap_opening(hand)
        known_draw = {**opening, "remaining_tiles": 69, "active_seat": "self", "drawn": "9m"}
        visible_rivers = rivers("9m 3p 4p", "1p 2p 3s", "5s 6s 7s", "2m 5m 7m")
        returned = {**known_draw, "remaining_tiles": 57, "rivers": visible_rivers, "drawn": "N"}
        advice = AdviceSession(choices, {})
        self.assertEqual(advice.update(known_draw)[0], "你的出牌回合")
        for _ in range(60):
            advice.update({"status": "waiting", "message": "等待牌面"})

        status, options = advice.update(returned)
        self.assertEqual(status, "你的出牌回合")
        self.assertTrue(options)
        own_draws = [event["pai"] for event in advice.tracker.history
                     if event["type"] == "tsumo" and event["actor"] == 0]
        self.assertEqual(own_draws, ["9m", "3p", "4p", "N"])

    def test_prefer_tsumogiri_for_ambiguous_draw_order(self):
        hand = "1m 2m 3m 4m 6m 7p 8p 1s 2s 4s F F C".split()
        opening = gap_opening(hand)
        known_draw = {**opening, "remaining_tiles": 69, "active_seat": "self", "drawn": "9m"}
        returned = {**known_draw, "remaining_tiles": 57, "drawn": "N",
                    "rivers": rivers("9m 1m 2m", "1p 2p 3s", "5s 6s 7s", "2m 5m 7m")}
        advice = AdviceSession(choices, {})
        advice.update(known_draw)
        status, options = advice.update(returned)
        self.assertEqual(status, "你的出牌回合")
        self.assertTrue(options)
        self.assertTrue(advice.tracker.inferred_history)
        history = advice.tracker.history
        self.assertTrue(all(event["tsumogiri"] for event in history if event["type"] == "dahai"))
        self.assertTrue(all(event["pai"] == "?" for event in history
                            if event["type"] == "tsumo" and event["actor"] != 0))
        self.assertEqual([event["pai"] for event in history
                          if event["type"] == "tsumo" and event["actor"] == 0], ["9m", "1m", "2m", "N"])
        advice.update({**opening, "round": "东2局"})
        self.assertFalse(advice.tracker.inferred_history)

    def test_place_missed_pon_at_earliest_consistent_discard(self):
        hand = "1m 2m 3m 4m 6m 9m 7p 8p 1s 2s 4s F F".split()
        opening = gap_opening(hand)
        known_draw = {**opening, "remaining_tiles": 69, "active_seat": "self", "drawn": "3p"}
        called = {**opening["melds"], "right": [{"type": "pon", "tiles": ["9m"] * 3,
                                                 "from": "self", "called_idx": 0}]}
        returned = {**known_draw, "remaining_tiles": 58, "drawn": "N", "melds": called,
                    "hand": [tile for tile in hand if tile != "9m"] + ["P"],
                    "rivers": rivers("3p 4p", "1p 2p 3s", "5s 6s 7s", "2m 5m 7m")}
        advice = AdviceSession(choices, {})
        advice.update(known_draw)
        self.assertEqual(advice.update(returned)[0], "你的出牌回合")
        events = advice.tracker.history[3:6]
        self.assertEqual([(event["type"], event["actor"], event["pai"]) for event in events],
                         [("dahai", 0, "9m"), ("pon", 1, "9m"), ("dahai", 1, "1p")])
        self.assertFalse(events[2]["tsumogiri"])
        self.assertTrue(advice.tracker.inferred_history)

    def test_reconstruct_ankan_during_a_gap_after_riichi(self):
        hand = "1m 1m 1m 2m 3m 4m 6p 7p 8p 1s 2s F F".split()
        opening = gap_opening(hand)
        known_draw = {**opening, "remaining_tiles": 69, "active_seat": "self", "drawn": "9m"}
        visible_rivers = rivers("9m", "1p", "5s", "5m")
        visible_rivers["self"][0]["riichi"] = True
        melds = {**opening["melds"], "self": [{"type": "ankan", "tiles": ["1m"] * 4}]}
        returned = {**known_draw, "remaining_tiles": 64, "drawn": "N", "melds": melds,
                    "hand": [tile for tile in hand if tile != "1m"], "rivers": visible_rivers,
                    "scores": {**opening["scores"], "self": 24000}, "riichi_sticks": 1,
                    "dora_indicators": ["1s", "S"]}
        advice = AdviceSession(choices, {})
        advice.update(known_draw)
        self.assertEqual(advice.update(returned)[0], "你的出牌回合")
        self.assertEqual([event["type"] for event in advice.tracker.history[-4:]],
                         ["tsumo", "ankan", "dora", "tsumo"])

    def test_wrong_wall_count_does_not_reset_and_wrong_river_can_be_rebuilt(self):
        opening = gap_opening("1m 2m 3m 4m 6m 7p 8p 1s 2s 4s F F C".split())
        known_draw = {**opening, "remaining_tiles": 69, "active_seat": "self", "drawn": "9m"}
        returned = {**known_draw, "remaining_tiles": 57, "drawn": "N",
                    "rivers": rivers("9m 1m 2m", "1p 2p 3s", "5s 6s 7s", "2m 5m 7m")}
        advice = AdviceSession(choices, {})
        advice.update(known_draw)
        self.assertEqual(advice.update(returned)[0], "你的出牌回合")
        history = advice.tracker.history
        options = advice.options

        for misread in (65, None, 29):
            self.assertEqual(advice.update({**returned, "remaining_tiles": misread})[1], options)
            self.assertEqual(advice.tracker.position.remaining, 57)
            self.assertEqual(advice.tracker.history, history)

        corrected = {**returned, "rivers": rivers("9m 1m 2m", "8m 2p 3s", "5s 6s 7s", "2m 5m 7m")}
        self.assertEqual(advice.update(corrected)[0], "你的出牌回合")
        self.assertEqual(advice.tracker.position.rivers[1][0][0], "8m")
        self.assertEqual(advice.tracker.history[:2], history[:2])

    def test_midround_bootstrap_uses_default_discards_without_known_opening(self):
        opening = gap_opening("1m 2m 3m 4m 6m 7p 8p 1s 2s 4s F F C".split())
        returned = {**opening, "remaining_tiles": 57, "active_seat": "self", "drawn": "N",
                    "rivers": rivers("9m 1m 2m", "1p 2p 3s", "5s 6s 7s", "2m 5m 7m")}
        advice = AdviceSession(choices, {})
        self.assertEqual(advice.update(returned)[0], "你的出牌回合")
        self.assertTrue(advice.tracker.inferred_history)

    def test_current_hand_suggestions_survive_unread_public_state(self):
        hand = "1m 2m 3m 4m 6m 7p 8p 1s 2s 4s F F C".split()
        opening = gap_opening(hand)
        cleared = {**opening, "remaining_tiles": 69, "active_seat": "self", "drawn": "9m"}
        tile_names = dict.fromkeys((*hand, "9m"), "牌")

        def snapshot(reading):
            return snapshot_discards(reading, tile_names, lambda _: [],
                                     lambda *args, **kwargs: {"shanten": 2, "ukeire": 12})

        advice = AdviceSession(choices, tile_names, snapshot)
        status, options = advice.update({**cleared, "status": "inconclusive", "remaining_tiles": None})
        self.assertEqual(status, "你的出牌回合")
        self.assertTrue(advice.snapshot_active)
        self.assertEqual(len(options), 3)
        self.assertEqual(options[0]["detail"], "2 向听 · 12 张")
        self.assertEqual(advice.update({"status": "waiting", "message": "等待牌面"})[1], options)
        self.assertFalse(advice.update({**opening, "status": "inconclusive"})[1])

        advice.update({**cleared, "status": "inconclusive"})
        self.assertIn("prob", advice.update(cleared)[1][0])
        self.assertFalse(advice.snapshot_active)

    def test_wall_conservation_invariant_prunes_impossible_remaining_immediately(self):
        from round_tracker import View, opening_state

        hand = "1m 2m 3m 4m 6m 7p 8p 1s 2s 4s F F C".split()
        opening = gap_opening(hand)
        goal_ok = View.from_reading({**opening, "remaining_tiles": 69, "drawn": "9m", "active_seat": "self"})
        start, _ = opening_state(goal_ok, False)
        goal_impossible = View.from_reading({**opening, "remaining_tiles": 65, "drawn": "9m", "active_seat": "self"})
        with patch("round_tracker.possible_prefix") as prefix_check:
            self.assertIsNone(reconcile(start, goal_impossible, infer_missing=True))
            prefix_check.assert_not_called()

    def test_open_meld_ignores_false_self_riichi_in_tracker_and_snapshot(self):
        opening = gap_opening("1m 2m 3m 4m 6m 4p 6p 3s 4s 6s 7s 8s F".split())
        advice = AdviceSession(choices, {})
        advice.update(opening)
        exposed = [{"type": "chi", "tiles": ["5m", "4m", "6m"], "from": "left", "called": "5m", "called_idx": 0},
                   {"type": "chi", "tiles": ["5p", "4p", "6p"], "from": "left", "called": "5p", "called_idx": 0}]
        open_hand = "1m 2m 3m 3s 4s 6s 7s".split()
        # A false sideways tile in rivers["self"] must never mark an open hand as riichi.
        false_riichi_river = [{"pai": "F", "riichi": True}, {"pai": "8s", "riichi": False}]
        reading = {
            **opening, "remaining_tiles": 66, "active_seat": "self",
            "hand": open_hand, "drawn": "5sr", "drawn_slot": True,
            "melds": {**opening["melds"], "self": exposed},
            "rivers": {**opening["rivers"], "self": false_riichi_river},
            "riichi": {"self": True},
        }
        names = {tile: tile for tile in (*open_hand, "5sr", "F", "8s", "5m", "4m", "6m", "5p", "4p", "6p")}
        ranked = snapshot_discards(reading, names, lambda _b: [],
                                   lambda _b, tile, **_kw: {"shanten": 0 if tile == "1m" else 1, "ukeire": 8})
        self.assertEqual(len(ranked), 3)
        self.assertEqual(ranked[0]["_tile"], "1m")

        from round_tracker import View, confirmed_screen_riichi
        self.assertNotIn("self", confirmed_screen_riichi(reading))
        view = View.from_reading(reading)
        self.assertFalse(any(flag for _, flag in view.rivers[0]))

    def test_transient_opponent_meld_drop_reuses_confirmed_opponent_melds(self):
        hand = "1m 2m 3m 4m 6m 7p 8p 1s 2s 4s F F C".split()
        opening = gap_opening(hand)
        advice = AdviceSession(lambda _h: [candidate("dahai", "切 九万", 100, "9m")], {})
        advice.update(opening)
        advice.update({**opening, "remaining_tiles": 69, "drawn": "9m", "active_seat": "self"})
        advice.update({**opening, "remaining_tiles": 69, "rivers": rivers("9m", "", "", "")})
        across_chi = [{"type": "chi", "tiles": ["5p", "3p", "4p"], "from": "right", "called": "5p", "called_idx": 0}]
        with_meld = {**opening, "remaining_tiles": 68, "rivers": rivers("9m", "", "1p", ""),
                     "melds": {**opening["melds"], "across": across_chi}}
        self.assertEqual(advice.update(with_meld)[0], "等待你出牌")
        self.assertTrue(advice.tracker.synchronized)
        # Transient blur drops across's meld while meld_counts["across"] is None.
        blurred = {**with_meld, "remaining_tiles": 67, "rivers": rivers("9m", "", "1p", "2p"),
                   "melds": {**opening["melds"], "across": []},
                   "meld_counts": {"self": 0, "right": 0, "across": None, "left": 0}}
        self.assertEqual(advice.update(blurred)[0], "等待你出牌")
        self.assertTrue(advice.tracker.synchronized)
        self.assertEqual(len(advice.tracker.position.melds[2]), 1)

    def test_closed_hand_ignores_earlier_false_sideways_when_sticks_confirmed_zero(self):
        from round_tracker import View, confirmed_screen_riichi

        hand = "1m 2m 3m 4m 6m 7p 8p 1s 2s 4s F F C".split()
        opening = gap_opening(hand)
        earlier_false = {
            **opening, "remaining_tiles": 66, "riichi_sticks": 0, "riichi_sticks_ocr": 0,
            "rivers": {**opening["rivers"], "self": [{"pai": "9m", "riichi": True}, {"pai": "1p", "riichi": False}]},
            "riichi": {"self": True},
        }
        self.assertNotIn("self", confirmed_screen_riichi(earlier_false))
        self.assertFalse(any(flag for _, flag in View.from_reading(earlier_false).rivers[0]))

        latest_riichi = {
            **earlier_false,
            "rivers": {**opening["rivers"], "self": [{"pai": "9m", "riichi": False}, {"pai": "1p", "riichi": True}]},
        }
        self.assertIn("self", confirmed_screen_riichi(latest_riichi))
        self.assertTrue(View.from_reading(latest_riichi).rivers[0][-1][1])


if __name__ == "__main__":
    unittest.main()
