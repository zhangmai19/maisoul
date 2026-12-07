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


if __name__ == "__main__":
    unittest.main()
