import unittest

from advice import AdviceSession
from confirmation import Confirmations
from test_advice import choices, gap_opening, rivers


class ConfirmationTests(unittest.TestCase):
    def setUp(self):
        hand = "1m 2m 3m 4m 6m 7p 8p 1s 2s 4s F F C".split()
        self.opening = gap_opening(hand)
        names = {tile: tile for tile in (*hand, "9m", "N", "E", "3s", "5p", "7m", "8m")}
        names.update({"3s": "三索", "N": "北", "E": "东"})
        self.confirmations = Confirmations(names)
        self.advice = AdviceSession(choices, names)

    def feed(self, row):
        self.confirmations.bind(row)
        result = self.advice.update(self.confirmations.apply(row))
        self.confirmations.observe(row, self.advice.tracker, self.advice.riichi_seats)
        return result

    def test_late_draw_reply_replays_old_turn_without_replacing_current_draw(self):
        self.feed(self.opening)
        missing = {**self.opening, "status": "inconclusive", "checks": ["unread_tiles"],
                   "remaining_tiles": 69, "drawn_slot": True, "drawn": None}
        self.feed(missing)
        self.assertIsNone(self.confirmations.prompt)
        self.feed(missing)
        prompt = self.confirmations.prompt
        self.assertEqual(prompt["text"], "刚摸到的是什么牌？")

        later = {**self.opening, "remaining_tiles": 65, "drawn_slot": True, "drawn": "E", "active_seat": "self",
                 "rivers": rivers("N", "7m", "8m", "9m")}
        self.assertTrue(self.feed(later)[1])
        self.assertEqual(self.confirmations.prompt["id"], prompt["id"])
        self.assertEqual(self.confirmations.answer(prompt["id"], "北"), (True, None))
        self.assertIsNone(self.confirmations.prompt)
        self.assertEqual(self.confirmations.apply(later)["drawn"], "E")
        self.assertEqual(self.confirmations.replay(self.advice)[0], "你的出牌回合")
        draws = [event["pai"] for event in self.advice.tracker.history if event["type"] == "tsumo" and event["actor"] == 0]
        self.assertEqual(draws, ["N", "E"])

    def test_discard_reply_repairs_inconclusive_frame_and_skip_is_not_repeated(self):
        opening = {**self.opening, "dealer": "left"}
        self.feed(opening)
        unread = {**opening, "status": "inconclusive", "checks": ["unread_tiles"], "remaining_tiles": 69,
                  "rivers": {**opening["rivers"], "left": [{"pai": None, "riichi": False}]}}
        self.feed(unread)
        self.feed(unread)
        first = self.confirmations.prompt["id"]
        self.assertTrue(self.confirmations.answer(first, "未知")[1])
        self.assertEqual(self.confirmations.prompt["id"], first)
        self.assertEqual(self.confirmations.answer(first, "三索"), (True, None))
        corrected = self.confirmations.apply(unread)
        self.assertEqual(corrected["status"], "visible")
        self.assertEqual(corrected["rivers"]["left"][0]["pai"], "3s")
        self.confirmations.replay(self.advice)
        self.assertEqual(self.advice.tracker.position.rivers[3], (("3s", False),))

        later = {**unread, "round": "东2局", "rivers": {**opening["rivers"], "left": [{"pai": None, "riichi": False}]}}
        self.feed(later)
        self.feed(later)
        new = self.confirmations.prompt["id"]
        self.assertNotEqual(first, new)
        self.assertEqual(self.confirmations.answer(first, "N"), (False, None))
        self.assertEqual(self.confirmations.answer(new, None), (False, None))
        self.feed(later)
        self.feed(later)
        self.assertIsNone(self.confirmations.prompt)

    def test_own_discard_is_determined_by_the_two_hands_without_a_question(self):
        self.feed(self.opening)
        self.feed({**self.opening, "remaining_tiles": 69, "active_seat": "self", "drawn_slot": True, "drawn": "9m"})
        unread = {**self.opening, "status": "inconclusive", "checks": ["unread_tiles"], "remaining_tiles": 69,
                  "rivers": {**self.opening["rivers"], "self": [{"pai": None, "riichi": False}]}}
        self.feed(unread)
        self.feed(unread)
        self.assertIsNone(self.confirmations.prompt)
        self.assertEqual(self.advice.tracker.position.rivers[0], (("9m", False),))
        self.assertEqual(self.advice.tracker.history[-1]["pai"], "9m")
        self.assertIsNone(unread["rivers"]["self"][0]["pai"])

    def test_unique_own_chi_is_recovered_and_reused_if_the_meld_is_unread_again(self):
        hand = "1m 2m 3m 4m 6m 2p 3p 4p 3s 5s 5s F F".split()
        opening = {**gap_opening(hand), "dealer": "left"}
        self.feed(opening)
        self.feed({**opening, "remaining_tiles": 69, "active_seat": "left", "rivers": rivers("", "", "", "1p")})
        unseen = {**opening, "remaining_tiles": 69, "active_seat": "self", "meld_counts": {"self": 1},
                  "status": "inconclusive", "checks": ["hand_and_meld_count_conflict"],
                  "hand": [tile for tile in hand if tile not in ("2p", "3p")]}
        self.feed(unseen)
        self.assertTrue(self.advice.tracker.synchronized)
        meld = self.advice.tracker.position.melds[0][0]
        self.assertEqual((meld.kind, meld.called_tile, meld.consumed), ("chi", "1p", ("2p", "3p")))
        self.feed(unseen)
        self.feed(unseen)
        self.assertIsNone(self.confirmations.prompt)
        self.assertEqual(self.advice.tracker.current_frame(unseen)["melds"]["self"], [meld.visible()])
        self.assertFalse(unseen["melds"]["self"])

    def test_riichi_choice_and_meld_input_change_the_reading(self):
        opening = {**self.opening, "dealer": "left"}
        self.feed(opening)
        waiting = {**opening, "remaining_tiles": 69, "riichi_sticks": 1, "scores": {**opening["scores"], "left": None},
                   "rivers": rivers("", "", "", "9m")}
        self.feed(waiting)
        self.feed(waiting)
        question = self.confirmations.prompt
        self.assertEqual(question["choices"], [("上家", "left")])
        self.confirmations.answer(question["id"], "left")
        self.confirmations.replay(self.advice)
        self.assertEqual(self.advice.opponent_riichi, ["left"])

        with_meld = {**opening, "round": "东2局", "meld_counts": {"right": 1}}
        self.feed(with_meld)
        self.feed(with_meld)
        question = self.confirmations.prompt
        self.assertTrue(self.confirmations.answer(question["id"], "碰 5p 下家")[1])
        self.assertEqual(self.confirmations.answer(question["id"], "碰 5p 自己"), (True, None))
        group = self.confirmations.apply(with_meld)["melds"]["right"][0]
        self.assertEqual((group["type"], group["tiles"], group["from"]), ("pon", ["5p"] * 3, "self"))

    def test_choice_panel_occluding_river_does_not_trigger_river_confirmation(self):
        self.feed(self.opening)
        self.feed({**self.opening, "remaining_tiles": 69, "drawn": "9m", "active_seat": "self"})
        self.feed({**self.opening, "remaining_tiles": 69, "rivers": rivers("9m", "", "", "")})
        occluded = {
            **self.opening, "remaining_tiles": 66, "status": "inconclusive", "checks": ["unread_tiles"],
            "reaction_prompt": True, "call_groups": ((("3s", "4s"), (.60, .77)),),
            "rivers": {**rivers("9m", "1p", "2p", "5s"), "self": [{"pai": None, "riichi": False}]},
        }
        self.feed(occluded)
        self.feed(occluded)
        self.assertIsNone(self.confirmations.prompt)

    def test_river_confirmation_resolves_when_questioned_tile_is_called_away(self):
        hand = "1m 2m 3m 4m 6m 2p 3p 5pr 3s 5s 5s F F".split()
        opening = {**gap_opening(hand), "dealer": "left"}
        self.feed(opening)
        unread_left = {
            **opening, "status": "inconclusive", "checks": ["unread_tiles"], "remaining_tiles": 69,
            "active_seat": "left", "reaction_prompt": True,
            "rivers": {**opening["rivers"], "left": [{"pai": None, "riichi": False}]},
        }
        self.feed(unread_left)
        self.assertIsNotNone(self.confirmations.prompt)
        self.assertIn("上家第 1 张弃牌", self.confirmations.prompt["text"])

        # We chi left's 1st discard (4p): left's river shrinks back to 0 tiles and tracker synchronizes.
        after_chi = {
            **opening, "remaining_tiles": 69, "active_seat": "self", "meld_counts": {"self": 1},
            "hand": [tile for tile in hand if tile not in ("3p", "5pr")],
            "melds": {
                **opening["melds"],
                "self": [{"type": "chi", "tiles": ["4p", "3p", "5pr"], "called": "4p", "called_idx": 0, "from": "left"}],
            },
        }
        self.feed({**opening, "remaining_tiles": 69, "active_seat": "left", "rivers": rivers("", "", "", "4p")})
        # Re-create pending prompt right before the call resolves on the post-call frame.
        self.confirmations.pending = {
            "target": ("river", "left", 0, ()), "text": "上家第 1 张弃牌是什么？",
            "entry": "输入牌", "choices": [], "anchors": None, "id": 99,
        }
        self.feed(after_chi)
        self.assertTrue(self.advice.tracker.synchronized)
        self.assertIsNone(self.confirmations.prompt)

    def test_settlement_clears_stale_confirmation_and_river_mismatch_skips_prompt(self):
        opening = {**self.opening, "dealer": "left"}
        self.feed(opening)
        occluded = {
            **opening, "status": "inconclusive", "checks": ["unread_tiles", "river_wall_mismatch"],
            "remaining_tiles": 69, "rivers": {**opening["rivers"], "left": [{"pai": None, "riichi": False}]},
        }
        self.feed(occluded)
        self.feed(occluded)
        self.assertIsNone(self.confirmations.prompt)

        unread = {**occluded, "checks": ["unread_tiles"]}
        self.feed(unread)
        self.feed(unread)
        self.assertIsNotNone(self.confirmations.prompt)
        self.feed({"status": "settlement", "source_hwnd": opening.get("source_hwnd", 0)})
        self.assertIsNone(self.confirmations.prompt)


if __name__ == "__main__":
    unittest.main()
