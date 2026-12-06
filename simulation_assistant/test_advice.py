"""Regression coverage for reaction prompts and sticky decisions."""

import json
import os
from pathlib import Path
import unittest

from advice import AdviceSession
from round_tracker import SEATS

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


class AdviceTests(unittest.TestCase):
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
        for _ in range(5):
            self.assertEqual(advice.update({"status": "inconclusive"})[1], shown)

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


if __name__ == "__main__":
    unittest.main()
