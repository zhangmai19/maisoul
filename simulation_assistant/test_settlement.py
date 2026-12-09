import os
from pathlib import Path
import random
import unittest

from PIL import Image, ImageDraw

from auto_discard import AutoDiscard, Observation, SettlementPlan, make_observation
from settlement_screen import LAYOUT_SIZE, detect_settlement
from test_auto_discard import SimulatedClock, SimulatedMouse


def settlement_observation(captured, now, *, window=42, shade=70):
    reading = {
        "status": "settlement",
        "source_hwnd": window,
        "captured_ns": captured,
        "frame_size": (1920, 1080),
        "settlement": {"point": (.913, .93), "layout": bytes([shade] * (3 * LAYOUT_SIZE[0] * LAYOUT_SIZE[1])).hex()},
    }
    return make_observation(reading, None, pending_confirmation=False, now=now, captured_now=captured)


class SettlementTests(unittest.TestCase):
    def test_button_on_real_draw_screen_and_similar_positions_on_other_screens(self):
        data = Path(os.environ.get("MAISOUL_DATA", Path(__file__).resolve().parent.parent / "data"))
        if not (data / "5.png").is_file():
            self.skipTest("Set MAISOUL_DATA to the directory with screenshot 5.png.")
        with Image.open(data / "5.png") as image:
            draw = image.convert("RGB").resize((1919, 1079))
        found = detect_settlement(draw)
        self.assertIsNotNone(found)
        self.assertAlmostEqual(found["point"][0], 1752 / draw.width, delta=.01)
        self.assertAlmostEqual(found["point"][1], 1003 / draw.height, delta=.01)
        for name in ("1.png", "4.png", "6.png"):
            with self.subTest(name=name), Image.open(data / name) as image:
                self.assertIsNone(detect_settlement(image.convert("RGB").resize(draw.size)))
        ImageDraw.Draw(draw).rectangle((820, 170, 1450, 300), fill=(175, 52, 68))
        self.assertIsNone(detect_settlement(draw))

    def test_manual_and_replay_never_arm_confirmation(self):
        auto = AutoDiscard(SimulatedClock(), random.Random(317))
        auto.update(settlement_observation(10**9, 0))
        self.assertIsNone(auto.next_plan(0))
        self.assertIsNone(auto.settlement_plan)
        self.assertIsNone(settlement_observation(10**9, 0, window=0).settlement)

    def test_each_page_has_one_click_with_a_fresh_frame_and_a_new_delay(self):
        clock = SimulatedClock()
        auto = AutoDiscard(clock, random.Random(317), clock)
        mouse = SimulatedMouse(clock)
        auto.enabled.set()

        for shade in (70, 140):
            start = clock.now
            stamp = 10**9 + round(start * 10**9)
            auto.update(settlement_observation(stamp, start, shade=shade))
            self.assertIsNone(auto.next_plan(start))
            pending = auto.settlement_plan
            self.assertTrue(1 <= pending.deadline - start <= 2)
            clock.now = pending.deadline - .20
            auto.update(settlement_observation(stamp + 10**9, clock.now, shade=shade + 5))
            plan = auto.next_plan(clock.now)
            self.assertIsInstance(plan, SettlementPlan)
            self.assertTrue(auto.execute(plan, mouse))
            at, point = mouse.clicks[-1]
            self.assertTrue(1 <= at - start <= 2)
            self.assertEqual(point, (1653, 1044))
            # Mirror the successful worker path. Brief losses or slight animation cannot replay a click.
            auto.clicked_settlement = plan.screen
            auto.update(Observation())
            self.assertIsNone(auto.next_plan(clock.now))
            clock.now += .3
            auto.update(settlement_observation(stamp + 2 * 10**9, clock.now, shade=shade + 8))
            self.assertIsNone(auto.next_plan(clock.now))
            self.assertIsNone(auto.settlement_plan)

        self.assertEqual(len(mouse.positions), 20)
        self.assertEqual(len(mouse.clicks), 2)
        auto.update(Observation(new_deal=True))
        self.assertIsNone(auto.next_plan(clock.now))
        self.assertIsNone(auto.clicked_settlement)

    def test_no_click_with_one_frame_a_changed_page_or_manual_mode(self):
        for change in ("one frame", "page changed", "manual"):
            with self.subTest(change=change):
                clock = SimulatedClock()
                mouse = SimulatedMouse(clock)
                auto = AutoDiscard(clock, random.Random(317), clock)
                auto.enabled.set()
                original = settlement_observation(10**9, 0)
                auto.update(original)
                auto.next_plan(0)
                clock.now = auto.settlement_plan.deadline - .20
                refreshed = 10**9 if change == "one frame" else 2 * 10**9
                auto.update(settlement_observation(refreshed, clock.now))
                plan = auto.next_plan(clock.now)
                if change == "one frame":
                    self.assertIsNone(plan)
                    self.assertFalse(mouse.positions)
                    continue
                self.assertIsInstance(plan, SettlementPlan)
                if change == "page changed":
                    auto.update(settlement_observation(refreshed, clock.now, shade=140))
                elif change == "manual":
                    auto.enabled.clear()
                self.assertFalse(auto.execute(plan, mouse))
                self.assertFalse(mouse.clicks)


if __name__ == "__main__":
    unittest.main()
