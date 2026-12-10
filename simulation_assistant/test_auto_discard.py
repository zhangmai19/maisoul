import math
import os
from pathlib import Path
import random
import threading
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from advice import AdviceSession
from auto_discard import (WAITING_FOR_MODEL, Action, AutoDiscard, Board, ButtonPlan, Controls, Discard, Observation, Plan, SwitchPlan,
                          choose_discard, make_observation, selected_button)
from snapshot_advice import snapshot_discards
from test_advice import candidate, gap_opening, rivers


class SimulatedClock:
    def __init__(self):
        self.now = 0.
        self.stopped = False

    def __call__(self):
        return self.now

    def is_set(self):
        return self.stopped

    def wait(self, delay):
        self.now += delay
        return self.stopped


class SimulatedMouse:
    def __init__(self, clock):
        self.clock = clock
        self.current = (100, 100)
        self.positions = []
        self.clicks = []
        self.foreground = True
        self.drag = False
        self.take_over = False

    def escape_pressed(self):
        return False

    def client_rect(self, window, frame_size):
        return (-100, 40, *frame_size) if self.foreground else None

    def can_click(self, window, point):
        return not self.drag

    def cursor(self):
        return self.current

    def move(self, point):
        self.positions.append(point)
        self.current = (point[0] + 3, point[1]) if self.take_over else point

    def click(self):
        self.clicks.append((self.clock(), self.current))
        return True


def board_for_test(*, expires=2):
    round_key = (42, "东1局", 0, "self")
    turn = (*round_key, 68, ())
    return Board(42, round_key, turn, expires, (1920, 1080), ("5m", "5mr", "5m"),
                 ((200, 930, 280, 1060), (295, 930, 375, 1060), (500, 930, 580, 1060)),
                 "5m", (Discard("5m", 55, True), Discard("5mr", 45)))


class AutoDiscardTests(unittest.TestCase):
    def test_next_draw_after_left_reaction_uses_the_model_without_waiting(self):
        hand = "1m 2m 3m 4m 6m 2p 3p 7p 8p 1s 4s F C".split()
        opening = {**gap_opening(hand), "dealer": "left"}

        def evaluate(history):
            if history[-1]["type"] == "dahai":
                return [candidate("none", "跳过", 96), candidate("chi", "吃", 4, "1p", ("2p", "3p"))]
            return [candidate("dahai", "切 九万", 98, "9m")]

        advice = AdviceSession(evaluate, {})
        advice.update(opening)
        left = {**opening, "remaining_tiles": 69, "active_seat": "left", "rivers": rivers("", "", "", "1p"),
                "reaction_prompt": True, "action_buttons": {"chi": (.53, .76), "none": (.68, .76)},
                "captured_ns": 10**9, "frame_size": (1920, 1080)}
        advice.update(left)
        reaction = make_observation(left, advice, pending_confirmation=False, now=0, captured_now=10**9)
        self.assertIsNotNone(reaction.left_reaction)
        without_scores = make_observation(left, None, pending_confirmation=False, now=0, captured_now=10**9)
        self.assertEqual(without_scores.left_reaction, reaction.left_reaction)

        draw = {**left, "remaining_tiles": 68, "active_seat": "self", "drawn": "9m", "drawn_slot": True,
                "reaction_prompt": False, "action_buttons": {}, "captured_ns": 3 * 10**9,
                "hand_reference_size": (1920, 1080),
                "hand_boxes": [(180 + 105 * i, 940, 268 + 105 * i, 1060) for i in range(14)]}
        advice.update(draw)
        next_turn = make_observation(draw, advice, pending_confirmation=False, now=2, captured_now=3 * 10**9)
        self.assertIsNotNone(next_turn.board)

        clock = SimulatedClock()
        mouse = SimulatedMouse(clock)
        auto = AutoDiscard(clock, random.Random(5), clock)
        auto.enabled.set()
        auto.update(reaction)
        self.assertEqual(auto.next_plan(0).action.kind, "none")
        auto.update(replace(next_turn, board=None))
        self.assertIsNone(auto.next_plan(2))
        auto.update(next_turn)
        clock.now = 2
        immediate = auto.next_plan(2)
        self.assertIsInstance(immediate, Plan)
        self.assertEqual(immediate.discard.tile, "9m")
        self.assertLess(immediate.deadline, 2.3)
        self.assertTrue(auto.execute(immediate, mouse))

        for interrupted in (False, True):
            other = AutoDiscard(clock, random.Random(5), clock)
            other.enabled.set()
            frame = next_turn
            if interrupted:
                other.update(reaction)
                other.next_plan(0)
                decision = list(next_turn.board.decision)
                rivers_before = decision[5]
                decision[5] = (rivers_before[0], (("1p", False),), *rivers_before[2:])
                frame = replace(frame, board=replace(frame.board, decision=tuple(decision)))
            other.update(frame)
            self.assertIsNone(other.next_plan(2))
            self.assertGreaterEqual(other.plan.deadline, 4)

    def test_prediction_is_bound_to_the_discard_when_the_call_buttons_appear(self):
        opening = {**gap_opening("1m 2m 3m 4m 6m 7p 8p 1s 2s 4s F F C".split()), "dealer": "left"}
        pon = candidate("pon", "碰 发", 81, "F", ["F", "F"])
        advice = AdviceSession(lambda _history: [pon, candidate("none", "跳过", 19)], {})
        advice.update(opening)
        discard = {**opening, "remaining_tiles": 69, "active_seat": "left", "rivers": rivers("", "", "", "F"),
                   "captured_ns": 10**9, "frame_size": (1920, 1080)}
        advice.update(discard)
        self.assertEqual(advice.action_choice["type"], "pon")
        self.assertIsNone(advice.action_target)

        shown = {**discard, "captured_ns": 2 * 10**9, "reaction_prompt": True,
                 "action_buttons": {"pon": (.53, .76), "none": (.68, .76)}}
        advice.update(shown)
        self.assertEqual(advice.action_target, ("left", "F"))
        observation = make_observation(shown, advice, pending_confirmation=False, now=0, captured_now=2 * 10**9)
        auto = AutoDiscard(threading.Event())
        auto.enabled.set()
        auto.update(observation)
        self.assertEqual(auto.next_plan(0).action.kind, "pon")

    def test_draw_and_confirmed_turn_can_recover_a_wrong_seat_highlight(self):
        hand = "1m 2m 3m 4m 6m 7p 8p 1s 2s 4s F F C".split()
        reading = {**gap_opening(hand), "remaining_tiles": 69, "drawn": "9m", "drawn_slot": True,
                   "turn_clock": True, "active_seat": "right", "frame_size": (1920, 1080),
                   "hand_reference_size": (1919, 1079), "captured_ns": 10**9,
                   "hand_boxes": [(180 + 105 * i, 940, 268 + 105 * i, 1060) for i in range(14)]}
        advice = AdviceSession(lambda _: [candidate("dahai", "切 九万", 95, "9m")], {})
        advice.update(reading)
        board = make_observation(reading, advice, pending_confirmation=False, now=0, captured_now=10**9).board
        self.assertEqual(board.choices[0].tile, "9m")
        for unsafe in ({**reading, "turn_clock": False}, {**reading, "captured_ns": 2 * 10**9}):
            self.assertIsNone(make_observation(unsafe, advice, pending_confirmation=False,
                                               now=0, captured_now=unsafe["captured_ns"]).board)

    @staticmethod
    def observe_switch(round_name, *, on, seen=0, win=False):
        reading = {"source_hwnd": 42, "round": round_name, "honba": 0, "dealer": "self",
                   "captured_ns": 10**9, "frame_size": (1920, 1080), "status": "visible",
                   "auto_win_switch": {"on": on, "point": (.021, .568)}}
        if win:
            reading.update(action_buttons={"hora": (.53, .77), "none": (.68, .76)}, win_button_verified=True)
        return make_observation(reading, None, pending_confirmation=False, now=seen, captured_now=10**9)

    def test_reads_left_toolbar_win_switch_in_live_layout(self):
        import numpy as np
        from PIL import Image
        from reaction_prompt import auto_win_switch

        data = Path(os.environ.get("MAISOUL_DATA", Path(__file__).resolve().parent.parent / "data"))
        if not all((data / name).is_file() for name in ("1.png", "11.png", "15.png")):
            self.skipTest("The toolbar captures are not installed.")

        def load(name):
            with Image.open(data / name) as image:
                return image.convert("RGB").resize((1919, 1079))

        live = load("15.png")  # The neighboring 「鸣」 is green but 「和」 is off.
        state = auto_win_switch(live)
        self.assertFalse(state["on"])
        self.assertEqual(state["point"], (40 / 1919, 613 / 1079))
        self.assertFalse(auto_win_switch(load("11.png"))["on"])
        self.assertIsNone(auto_win_switch(load("1.png")))

        pixels = np.array(live)
        red, green, blue = pixels[583:641, 14:64].astype(np.int16).transpose(2, 0, 1)
        ink = (blue > 125) & (green > 85) & (blue - red > 23) & (green - red > 10)
        pixels[583:641, 14:64][ink] = (59, 214, 71)
        self.assertTrue(auto_win_switch(Image.fromarray(pixels))["on"])
        pixels[583:641, 14:64] = (11, 27, 47)
        self.assertIsNone(auto_win_switch(Image.fromarray(pixels)))

    def test_native_win_switch_tracks_round_and_waits_for_model_in_south_four(self):
        clock = SimulatedClock()
        mouse = SimulatedMouse(clock)
        auto = AutoDiscard(clock, clock=clock)
        auto.enabled.set()
        auto.update(self.observe_switch("南3局", on=False))
        enable = auto.next_plan(0)
        self.assertIsInstance(enable, SwitchPlan)
        self.assertTrue(enable.desired)
        self.assertTrue(auto.execute(enable, mouse))
        self.assertEqual(mouse.clicks[-1][1], (-60, 653))
        auto.record_switch_attempt(enable, clicked=True)
        self.assertIsNone(auto.next_plan(.3))

        auto.update(self.observe_switch("南3局", on=True, seen=.7, win=True))
        self.assertTrue(auto.observation.win_prompt)
        self.assertIsNone(auto.next_plan(.7))
        auto.update(self.observe_switch("南4局", on=True, seen=1., win=True))
        self.assertIsNone(auto.target_for(enable, 1.))
        disable = auto.next_plan(1.)
        self.assertIsInstance(disable, SwitchPlan)
        self.assertFalse(disable.desired)
        self.assertTrue(auto.execute(disable, mouse))
        auto.record_switch_attempt(disable, clicked=True)
        auto.update(self.observe_switch("南4局", on=False, seen=1.1, win=True))
        self.assertIsNone(auto.target_for(disable, 1.1, final=True))
        self.assertIsNone(auto.next_plan(1.1))
        self.assertEqual(auto.observation.blocked, "南四等待模型评估和牌")

    def south_four_decision(self, *, self_draw, preferred, skip=True):
        hand = "1m 2m 3m 1p 2p 3p 7p 8p 9p 1s 2s E E".split()
        opening = {**gap_opening(hand), "round": "南4局", "dealer": "self" if self_draw else "left"}
        win = {"label": "和牌", "prob": 70, "mjai": {"type": "hora", "actor": 0, "target": 0 if self_draw else 3}}
        discard = candidate("dahai", "切 3s", 70, "3s")
        discard["mjai"]["tsumogiri"] = True
        alternative = discard if self_draw else candidate("none", "跳过", 70)
        choices = [win, alternative] if preferred == "hora" else [alternative, win]
        if self_draw:
            choices += [candidate("dahai", "切 1m", 2, "1m")]
        advice = AdviceSession(lambda _history: choices, {})
        advice.update(opening)
        buttons = {"hora": (.53, .77)}
        if skip:
            buttons["none"] = (.68, .76)
        reading = {**opening, "remaining_tiles": 69, "captured_ns": 10**9, "frame_size": (1920, 1080),
                   "action_buttons": buttons, "auto_win_switch": {"on": False, "point": (.021, .568)}}
        if self_draw:
            reading.update(active_seat="self", drawn="3s", drawn_slot=True, hand_reference_size=(1920, 1080),
                           hand_boxes=[(200 + i * 90, 945, 275 + i * 90, 1065) for i in range(14)])
        else:
            reading.update(active_seat="left", reaction_prompt=True, rivers=rivers("", "", "", "3s"))
        advice.update(reading)
        self.assertTrue(advice.tracker.synchronized)
        self.assertEqual(advice.action_choice["type"], preferred)
        return reading, advice

    def test_south_four_clicks_model_reaction_and_rechecks_the_source(self):
        for preferred, label, point in (("hora", "荣和", (918, 872)), ("none", None, (1206, 861))):
            with self.subTest(preferred=preferred):
                reading, advice = self.south_four_decision(self_draw=False, preferred=preferred)
                observation = make_observation(reading, advice, pending_confirmation=False, now=0, captured_now=10**9)
                clock = SimulatedClock()
                mouse = SimulatedMouse(clock)
                auto = AutoDiscard(clock, clock=clock)
                auto.enabled.set()
                auto.update(observation)
                plan = auto.next_plan(0)
                self.assertEqual(plan.action.kind, preferred)
                self.assertEqual(plan.action.label, label)
                self.assertTrue(auto.execute(plan, mouse))
                self.assertEqual(mouse.clicks[-1][1], point)
                changed = {**reading, "rivers": rivers("", "", "", "5s")}
                auto.update(make_observation(changed, advice, pending_confirmation=False, now=0, captured_now=10**9))
                self.assertIsNone(auto.target_for(plan, 0, final=True))

    def test_south_four_waits_instead_of_acting_on_an_older_model_decision(self):
        reading, advice = self.south_four_decision(self_draw=False, preferred="hora")
        later = {**reading, "captured_ns": 2 * 10**9, "win_button_verified": True}
        observation = make_observation(later, advice, pending_confirmation=False, now=0, captured_now=2 * 10**9)
        self.assertIsNone(observation.action)
        self.assertEqual(observation.blocked, "南四等待模型评估和牌")

    def test_south_four_executes_model_tsumo_or_its_specific_discard(self):
        for preferred, skip, label in (("hora", True, "自摸"), ("dahai", True, None), ("dahai", False, None)):
            with self.subTest(preferred=preferred, skip=skip):
                reading, advice = self.south_four_decision(self_draw=True, preferred=preferred, skip=skip)
                observation = make_observation(reading, advice, pending_confirmation=False, now=0, captured_now=10**9)
                clock = SimulatedClock()
                auto = AutoDiscard(clock, clock=clock)
                auto.enabled.set()
                auto.update(observation)
                plan = auto.next_plan(0)
                if preferred == "hora" or skip:
                    self.assertIsInstance(plan, ButtonPlan)
                    self.assertEqual(plan.action.kind, "hora" if preferred == "hora" else "none")
                    self.assertEqual(plan.action.label, label)
                else:
                    self.assertIsInstance(plan, Plan)
                    self.assertEqual(observation.board.choices, (Discard("3s", 70, True),))
                    self.assertEqual(plan.discard.tile, "3s")

    def test_win_switch_retries_once_only_after_a_new_capture(self):
        clock = SimulatedClock()
        auto = AutoDiscard(clock, clock=clock)
        auto.enabled.set()
        auto.update(self.observe_switch("东1局", on=False))
        plan = auto.next_plan(0)
        auto.record_switch_attempt(plan, clicked=False)
        self.assertIsNone(auto.next_plan(.8))
        auto.update(self.observe_switch("东1局", on=False, seen=.8))
        retry = auto.next_plan(.8)
        self.assertTrue(retry.retry)
        auto.record_switch_attempt(retry, clicked=False)
        auto.update(self.observe_switch("东1局", on=False, seen=2.))
        self.assertIsNone(auto.next_plan(2.))

    def test_manual_mode_only_closes_an_owned_win_switch(self):
        clock = SimulatedClock()
        mouse = SimulatedMouse(clock)
        auto = AutoDiscard(clock, clock=clock)
        auto.update(self.observe_switch("东1局", on=True))
        self.assertIsNone(auto.next_plan(0))
        auto.enabled.set()
        auto.update(self.observe_switch(None, on=False, win=True))
        self.assertIsNone(auto.next_plan(0))
        auto.update(self.observe_switch("东1局", on=False))
        enable = auto.next_plan(0)
        auto.enabled.clear()
        self.assertFalse(auto.execute(enable, mouse))
        auto.enabled.set()
        self.assertTrue(auto.execute(enable, mouse))
        auto.record_switch_attempt(enable, clicked=True)
        auto.enabled.clear()
        auto.update(self.observe_switch(None, on=True, seen=.7))
        restore = auto.next_plan(.7)
        self.assertFalse(restore.automatic)
        self.assertFalse(restore.desired)
        self.assertTrue(auto.execute(restore, mouse))
        auto.record_switch_attempt(restore, clicked=True)
        auto.update(self.observe_switch(None, on=False, seen=1.5))
        self.assertIsNone(auto.next_plan(1.5))
        self.assertFalse(auto.owned_win_switches)

    def test_recorded_meld_buttons_and_bank_clock(self):
        from PIL import Image
        from reaction_prompt import action_buttons, bank_clock_visible, skip_reference

        data = Path(os.environ.get("MAISOUL_DATA", Path(__file__).resolve().parent.parent / "data"))
        data /= "live-recognition-sample/edge-mgzk0xz7"
        if not (data / "12.png").is_file():
            self.skipTest("Set MAISOUL_DATA to the directory with the live captures.")

        def load(name):
            with Image.open(data / name) as image:
                return image.convert("RGB").resize((1919, 1079))

        ref = [skip_reference(load("12.png"))]
        self.assertEqual(set(action_buttons(load("12.png"), ref)), {"none", "pon"})
        self.assertEqual(set(action_buttons(load("16.png"), ref)), {"none", "chi"})
        self.assertEqual(action_buttons(load("15.png"), ref), {})
        self.assertEqual(set(action_buttons(load("12.png"), ())), {"none", "pon"})
        self.assertEqual(set(action_buttons(load("16.png"), ())), {"none", "chi"})
        self.assertEqual(action_buttons(load("02.png"), ()), {})
        self.assertTrue(bank_clock_visible(load("06.png")))
        self.assertFalse(bank_clock_visible(load("02.png")))

    def test_live_buttons_without_old_skip_caption_and_picker_border(self):
        from PIL import Image
        from reaction_prompt import action_buttons, find_skip, has_choice_panel, skip_reference

        data = Path(os.environ.get("MAISOUL_DATA", Path(__file__).resolve().parent.parent / "data"))
        if not (data / "15.png").is_file():
            self.skipTest("The newer button and picker screenshots are not installed.")

        def load(path):
            with Image.open(path) as image:
                return image.convert("RGB").resize((1919, 1079))

        old = skip_reference(load(data / "live-recognition-sample/edge-mgzk0xz7/12.png"))
        for name, expected in (("11.png", "pon"), ("12.png", "chi"), ("14.png", "reach"), ("15.png", "hora")):
            with self.subTest(name=name):
                frame = load(data / name)
                self.assertIsNone(find_skip(frame, old))
                self.assertEqual(set(action_buttons(frame, [old])), {"none", expected})
                self.assertFalse(has_choice_panel(frame))
        self.assertTrue(has_choice_panel(load(data / "13.png")))

    def test_live_kan_button_does_not_pick_up_table_art(self):
        from PIL import Image
        from reaction_prompt import action_buttons, choice_panel_bounds

        data = Path(os.environ.get("MAISOUL_DATA", Path(__file__).resolve().parent.parent / "data"))
        path = data / "18.png"
        if not path.is_file():
            self.skipTest("The live kan button capture is not installed.")
        with Image.open(path) as image:
            frame = image.convert("RGB").resize((1919, 1079))
        buttons = action_buttons(frame, ())
        self.assertEqual(set(buttons), {"kan", "none"})
        x, y = buttons["kan"]
        self.assertTrue(960 < x * frame.width < 1080)
        self.assertTrue(795 < y * frame.height < 855)
        self.assertIsNone(choice_panel_bounds(frame))

    def test_win_caption_matches_actual_ron_and_separates_other_buttons(self):
        from PIL import Image
        from reaction_prompt import action_buttons, confirmed_win_button, win_caption

        data = Path(os.environ.get("MAISOUL_DATA", Path(__file__).resolve().parent.parent / "data"))
        if not (data / "15.png").is_file():
            self.skipTest("The live win capture is not installed.")

        def load(name):
            with Image.open(data / name) as image:
                return image.convert("RGB").resize((1919, 1079))

        won = load("15.png")
        buttons = action_buttons(won, ())
        reference = win_caption(won, buttons["hora"])
        self.assertIsNotNone(reference)
        self.assertTrue(confirmed_win_button(won, buttons, [reference]))
        for name, kind in (("11.png", "pon"), ("12.png", "chi"), ("14.png", "reach")):
            frame = load(name)
            buttons = action_buttons(frame, ())
            self.assertFalse(confirmed_win_button(frame, {"hora": buttons[kind]}, [reference]))

    def test_confirmed_win_overrides_skip_and_pending_reach_in_automatic_mode(self):
        clock = SimulatedClock()
        mouse = SimulatedMouse(clock)
        auto = AutoDiscard(clock, clock=clock)
        board = board_for_test()
        reading = {"source_hwnd": 42, "round": "东1局", "honba": 0, "dealer": "self",
                   "captured_ns": 10**9, "frame_size": (1920, 1080), "status": "visible",
                   "rivers": {"right": [{"pai": "1p"}]}, "action_buttons": {"none": (.68, .76), "hora": (.53, .77)},
                   "reaction_prompt": True, "win_button_verified": True}
        advice = SimpleNamespace(action_choice={"type": "none"}, action_phase="reaction",
                                 action_target=("right", "1p"))
        ron = make_observation(reading, advice, pending_confirmation=True, now=0, captured_now=10**9)
        self.assertEqual(ron.action.label, "荣和")
        auto.update(ron)
        self.assertIsNone(auto.next_plan(0))
        auto.enabled.set()
        reach = Action("reach", replace(ron.controls, scope=(*ron.controls.scope, None)), (.49, .76))
        auto.pending_action = (reach, -.2)
        plan = auto.next_plan(0)
        self.assertEqual(plan.action.kind, "hora")
        self.assertIsNone(auto.pending_action)
        self.assertTrue(auto.execute(plan, mouse))
        self.assertEqual(mouse.clicks[-1][1], (918, 872))

        draw = {**reading, "active_seat": "self", "drawn_slot": True, "drawn": "9m", "reaction_prompt": False}
        tsumo = make_observation(draw, None, pending_confirmation=False, now=0, captured_now=10**9)
        self.assertEqual(tsumo.action.label, "自摸")
        uncertain = make_observation({**reading, "win_button_verified": False}, advice,
                                     pending_confirmation=False, now=0, captured_now=10**9)
        self.assertIsNone(uncertain.action)
        self.assertIsNone(uncertain.board)
        advice.win_choice = {"type": "hora"}
        legal = make_observation({**reading, "win_button_verified": False}, advice,
                                 pending_confirmation=False, now=0, captured_now=10**9)
        self.assertEqual(legal.action.label, "荣和")

    def test_windows_click_holds_before_releasing_and_recovers_a_rejected_release(self):
        import ctypes
        from windows_mouse import Input, WindowsMouse

        mouse = WindowsMouse.__new__(WindowsMouse)
        inputs = []
        delay = []

        def send(count, event, size):
            self.assertEqual(count, 1)
            self.assertEqual(size, ctypes.sizeof(Input))
            inputs.append(ctypes.cast(event, ctypes.POINTER(Input)).contents.mouse.dwFlags)
            return 0 if len(inputs) == 2 else 1

        mouse.api = SimpleNamespace(SendInput=send)

        def pause(duration):
            self.assertEqual(inputs, [0x0002])
            delay.append(duration)

        with patch("windows_mouse.time.sleep", side_effect=pause):
            self.assertTrue(mouse.click())
        self.assertEqual(inputs, [0x0002, 0x0004, 0x0004])
        self.assertGreaterEqual(delay[0], .05)

    def test_selection_rules(self):
        rng = random.Random(317)
        two = Discard("1m", 55), Discard("2m", 45)
        three = Discard("1m", 25), Discard("2m", 30), Discard("3m", 35)
        self.assertEqual(choose_discard((Discard("1m", 80), Discard("2m", 20)), rng).tile, "1m")
        self.assertEqual(choose_discard((Discard("1m", 70), Discard("2m", 30)), rng).tile, "1m")
        distribution = [choose_discard(two, rng).tile for _ in range(6000)]
        self.assertAlmostEqual(distribution.count("2m") / len(distribution), .60, delta=.025)
        distribution = [choose_discard(three, rng).tile for _ in range(6000)]
        for option in three:
            self.assertAlmostEqual(distribution.count(option.tile) / len(distribution), 1 / 3, delta=.025)
        self.assertEqual(choose_discard(two, SimpleNamespace(random=lambda: .59)).tile, "2m")
        self.assertEqual(choose_discard(two, SimpleNamespace(random=lambda: .60)).tile, "1m")

    def test_close_score_gap_includes_fifteen_percentage_points(self):
        low_roll = SimpleNamespace(random=lambda: .59)
        high_roll = SimpleNamespace(random=lambda: .60)
        for high, low in ((55, 43), (55, 40), (20.3, 5.3)):
            with self.subTest(high=high, low=low):
                choices = Discard("1m", high), Discard("2m", low)
                self.assertEqual(choose_discard(choices, low_roll).tile, "2m")
                self.assertEqual(choose_discard(choices, high_roll).tile, "1m")
        self.assertEqual(choose_discard((Discard("1m", 55), Discard("2m", 39.9)), low_roll).tile, "1m")
        choices = Discard("1m", 35), Discard("2m", 30), Discard("3m", 10)
        self.assertEqual(choose_discard(choices, low_roll).tile, "2m")
        self.assertEqual(choose_discard(choices, high_roll).tile, "1m")

    def test_moves_then_clicks_once_on_a_fresh_foreground(self):
        clock = SimulatedClock()
        mouse = SimulatedMouse(clock)
        auto = AutoDiscard(clock, random.Random(5), clock)
        board = board_for_test()
        auto.update(Observation(board, board.round_key, ()))
        self.assertIsNone(auto.next_plan(0))
        auto.enabled.set()
        self.assertIsNone(auto.next_plan(0))
        delay = auto.plan.deadline
        self.assertGreaterEqual(delay, 2)
        self.assertLessEqual(delay, 5)
        self.assertIsNone(auto.next_plan(delay - .3))
        clock.now = delay - .20
        fresh = replace(board, expires=clock.now + 1.3)
        auto.update(Observation(fresh, board.round_key, ()))
        plan = auto.next_plan(clock.now)
        self.assertIsNotNone(plan)
        self.assertTrue(auto.execute(plan, mouse))
        self.assertGreater(len(set(mouse.positions)), 5)
        at, point = mouse.clicks[0]
        self.assertTrue(2 <= at <= 5)
        # With this seed the recommendation is the separated draw, not the identical standing tile.
        self.assertEqual(point, (440, 1035))
        approach = [(100, 100), *mouse.positions[:10]]
        self.assertEqual(approach[-1], point)
        dx, dy = point[0] - 100, point[1] - 100
        self.assertGreater(abs(dx * (approach[5][1] - 100) - dy * (approach[5][0] - 100)) / math.hypot(dx, dy), 8)
        self.assertGreater(math.dist(approach[4], approach[5]), math.dist(approach[0], approach[1]))
        self.assertGreater(math.dist(approach[4], approach[5]), math.dist(approach[-2], approach[-1]))
        self.assertEqual(mouse.positions[-1], (440, 862))
        retreat = mouse.positions[10:]
        self.assertEqual(len(retreat), 8)
        self.assertTrue(all(y <= before[1] for before, (_, y) in zip([point, *retreat], retreat)))
        self.assertEqual(len(mouse.clicks), 1)
        self.assertAlmostEqual(clock.now - at, .215)
        self.assertIsNone(auto.next_plan(clock.now))

    def test_pointer_or_focus_change_after_click_cancels_retreat(self):
        for change in ("pointer", "foreground"):
            with self.subTest(change=change):
                clock = SimulatedClock()
                mouse = SimulatedMouse(clock)
                auto = AutoDiscard(clock, random.Random(5), clock)
                auto.enabled.set()
                board = board_for_test(expires=5)
                auto.update(Observation(board))
                plan = Plan(board, board.choices[0], .2, 1)
                click = mouse.click

                def click_and_interrupt():
                    sent = click()
                    if change == "pointer":
                        mouse.current = (800, 400)
                    else:
                        mouse.foreground = False
                    return sent

                mouse.click = click_and_interrupt
                self.assertTrue(auto.execute(plan, mouse))
                self.assertEqual(len(mouse.clicks), 1)
                self.assertEqual(len(mouse.positions), 10)

    def test_missing_target_does_not_substitute_a_lower_ranked_discard(self):
        clock = SimulatedClock()
        auto = AutoDiscard(clock, random.Random(5), clock)
        auto.enabled.set()
        board = replace(board_for_test(expires=8), choices=(Discard("N", 85), Discard("5mr", 15)))
        auto.update(Observation(board))
        self.assertIsNone(auto.next_plan(0))
        self.assertEqual(auto.plan.discard.tile, "N")
        self.assertIsNone(auto.next_plan(auto.plan.deadline))
        self.assertIsNone(auto.next_plan(5.01))

    def test_stale_board_or_manual_mouse_movement_never_sends_a_click(self):
        for change in ('stale', 'foreground', 'pointer', 'drag', 'manual'):
            with self.subTest(change=change):
                clock = SimulatedClock()
                auto = AutoDiscard(clock, random.Random(5), clock)
                mouse = SimulatedMouse(clock)
                auto.enabled.set()
                board = board_for_test()
                auto.update(Observation(board))
                auto.next_plan(0)
                clock.now = auto.plan.deadline - .20
                self.assertIsNone(auto.next_plan(clock.now))
                auto.update(Observation(replace(board, expires=5)))
                plan = auto.next_plan(clock.now)
                if change == 'stale':
                    auto.update(Observation())
                elif change == 'foreground':
                    mouse.foreground = False
                elif change == 'pointer':
                    mouse.take_over = True
                elif change == 'drag':
                    mouse.drag = True
                else:
                    auto.enabled.clear()
                self.assertFalse(auto.execute(plan, mouse))
                self.assertEqual(mouse.clicks, [])
                self.assertIsNone(auto.next_plan(clock.now))

    def test_replay_and_snapshot_are_never_eligible(self):
        hand = '1m 2m 3m 4m 6m 7p 8p 1s 2s 4s F F C'.split()
        opening = gap_opening(hand)
        reading = {**opening, 'source_hwnd': 42, 'remaining_tiles': 69, 'drawn': '9m', 'drawn_slot': True,
                   'active_seat': 'self', 'frame_size': (1920, 1080), 'hand_reference_size': (1919, 1079),
                   'hand_boxes': [(180 + 105 * i, 940, 268 + 105 * i, 1060) for i in range(14)], 'captured_ns': 10**9}
        advice = AdviceSession(lambda _: [candidate('dahai', '切 九万', 95, '9m')], {})
        advice.update(reading)
        eligible = make_observation(reading, advice, pending_confirmation=False, now=0., captured_now=10**9)
        self.assertIsNotNone(eligible.board)
        for raw in ({**reading, 'source_hwnd': 0}, {**reading, 'reaction_prompt': True}, {**reading, 'active_seat': 'left'}):
            self.assertIsNone(make_observation(raw, advice, pending_confirmation=False,
                                               now=0., captured_now=10**9).board)
        self.assertIsNone(make_observation(reading, advice, pending_confirmation=True, now=0., captured_now=10**9).board)
        advice.snapshot_active = True
        self.assertIsNone(make_observation(reading, advice, pending_confirmation=False, now=0., captured_now=10**9).board)

    def test_confirmed_discard_survives_the_wall_counter_glitch(self):
        hand = "1m 2m 3m 4m 6m 7p 8p 1s 2s 4s F F C".split()
        reading = {**gap_opening(hand), "source_hwnd": 42, "remaining_tiles": 69, "drawn": "9m",
                   "drawn_slot": True, "active_seat": "self", "frame_size": (1920, 1080),
                   "hand_reference_size": (1919, 1079), "captured_ns": 10**9,
                   "hand_boxes": [(180 + 105 * i, 940, 268 + 105 * i, 1060) for i in range(14)]}
        advice = AdviceSession(lambda _: [candidate("dahai", "切 九万", 95, "9m")], {})
        advice.update(reading)
        pristine = make_observation(reading, advice, pending_confirmation=False, now=0, captured_now=10**9)
        advice.tracker.synchronized = False
        advice.tracker.reading = None
        reread = {**reading, "remaining_tiles": 9, "status": "inconclusive",
                  "checks": ["score_and_riichi_stick_total_conflict"]}
        result = make_observation(reread, advice, pending_confirmation=False, now=0, captured_now=10**9)
        self.assertEqual(result.board.turn, pristine.board.turn)
        self.assertEqual(result.turn, pristine.turn)
        self.assertEqual(result.board.point(result.board.choices[0]), pristine.board.point(pristine.board.choices[0]))
        changed = make_observation({**reread, "drawn": "8m"}, advice,
                                   pending_confirmation=False, now=0, captured_now=10**9)
        self.assertIsNone(changed.board)

    def test_unreliable_frame_keeps_the_west_probability_and_never_sends_shanten_discard(self):
        hand = "1m 2m 3m 4m 6m 7p 8p 1s 2s 4s F F W".split()
        reading = {**gap_opening(hand), "remaining_tiles": 69, "drawn": "9m", "drawn_slot": True, "active_seat": "self",
                   "frame_size": (1920, 1080), "hand_reference_size": (1920, 1080), "captured_ns": 10**9,
                   "hand_boxes": [(180 + 105 * i, 940, 268 + 105 * i, 1060) for i in range(14)]}
        model = lambda _: [candidate("dahai", "切 西", 65.7, "W"), candidate("dahai", "切 六万", 33.9, "6m")]
        estimate = lambda _: [{"label": "切 一万", "_tile": "1m", "detail": "1 向听 · 8 张"}]
        advice = AdviceSession(model, {}, estimate)
        advice.update(reading)
        clock = SimulatedClock()
        mouse = SimulatedMouse(clock)
        auto = AutoDiscard(clock, rng=random.Random(5), clock=clock)
        auto.enabled.set()
        auto.update(make_observation(reading, advice, pending_confirmation=False, now=0, captured_now=10**9))
        auto.next_plan(0)
        self.assertEqual(auto.plan.discard.tile, "W")

        glitch = {**reading, "hand": ["W"] * 4 + hand[4:], "status": "inconclusive",
                  "checks": ["more_than_four_copies"], "captured_ns": 2 * 10**9}
        displayed = advice.update(glitch)[1]
        self.assertEqual(displayed[0], {"label": "切 西", "prob": 65.7})
        self.assertFalse(advice.snapshot_active)
        auto.update(make_observation(glitch, advice, pending_confirmation=False, now=1, captured_now=2 * 10**9))
        self.assertIsNone(auto.next_plan(4))
        self.assertEqual(mouse.clicks, [])
        new_riichi = {**reading, "captured_ns": 3 * 10**9, "riichi_sticks_ocr": 1}
        self.assertIsNone(make_observation(new_riichi, advice, pending_confirmation=False,
                                           now=2, captured_now=3 * 10**9).board)

        recovered = {**reading, "captured_ns": 5 * 10**9}
        advice.update(recovered)
        auto.update(make_observation(recovered, advice, pending_confirmation=False, now=4, captured_now=5 * 10**9))
        plan = auto.next_plan(4)
        self.assertEqual(plan.discard.tile, "W")
        clock.now = 4
        self.assertTrue(auto.execute(plan, mouse))

        shanten_only = AdviceSession(lambda _: [], {}, estimate)
        self.assertIn("向听", shanten_only.update(recovered)[1][0]["detail"])
        observation = make_observation(recovered, shanten_only, pending_confirmation=False, now=4, captured_now=5 * 10**9)
        self.assertIsNone(observation.board)
        self.assertEqual(observation.blocked, WAITING_FOR_MODEL)

    def test_chi_without_seat_highlight_clicks_one_of_two_identical_five_bamboo(self):
        hand = "1m 2m 3m 4m 6m 2p 3p 4p 3s 5s 5s F F".split()
        opening = {**gap_opening(hand), "dealer": "left"}
        discard_five = candidate("dahai", "切 五索", 95, "5s")
        discard_five["mjai"]["tsumogiri"] = True
        advice = AdviceSession(lambda _: [discard_five], {})
        advice.update(opening)
        advice.update({**opening, "remaining_tiles": 69, "rivers": rivers("", "", "", "1p")})

        exposed = {"type": "chi", "tiles": ["1p", "2p", "3p"], "from": "left", "called": "1p", "called_idx": 0}
        standing = [tile for tile in hand if tile not in ("2p", "3p")]
        reading = {**opening, "remaining_tiles": 69, "captured_ns": 10**9, "hand": standing,
                   "melds": {**opening["melds"], "self": [exposed]}, "active_seat": None,
                   "frame_size": (1920, 1080), "hand_reference_size": (1920, 1080),
                   "hand_boxes": [(200 + i * 90, 945, 275 + i * 90, 1065) for i in range(len(standing))]}
        self.assertEqual(advice.update(reading)[0], "你的出牌回合")
        observation = make_observation(reading, advice, pending_confirmation=False, now=0, captured_now=10**9)
        self.assertTrue(observation.after_call)
        self.assertEqual(observation.board.choices, (Discard("5s", 95),))
        clock = SimulatedClock()
        mouse = SimulatedMouse(clock)
        auto = AutoDiscard(clock, clock=clock)
        auto.enabled.set()
        auto.update(observation)
        plan = auto.next_plan(0)
        self.assertIsInstance(plan, Plan)
        self.assertLess(plan.deadline, .3)
        self.assertTrue(auto.execute(plan, mouse))
        self.assertEqual(mouse.clicks[0][1], (768, 1045))
        for different in ({**reading, "active_seat": "left"}, {**reading, "reaction_prompt": True}):
            self.assertIsNone(make_observation(different, advice, pending_confirmation=False,
                                               now=0, captured_now=10**9).board)

        names = dict(zip(standing, standing))
        ranked = snapshot_discards(reading, names, lambda _board: [], lambda _board, tile, **_kwargs:
                                   {"shanten": 0 if tile == "5s" else 1, "ukeire": 2})
        self.assertEqual(ranked[0]["_tile"], "5s")

    def test_missing_focus_before_input_does_not_consume_a_click_or_reselect_the_tile(self):
        clock = SimulatedClock()
        mouse = SimulatedMouse(clock)
        auto = AutoDiscard(clock, clock=clock)
        auto.enabled.set()
        board = board_for_test(expires=12)
        auto.update(Observation(board, bank=True))
        first = auto.next_plan(0)
        mouse.foreground = False
        self.assertFalse(auto.execute(first, mouse))
        auto.record_attempt(first)
        self.assertIsNone(auto.next_plan(.3))
        self.assertNotIn(board.turn, auto.attempted)
        mouse.foreground = True
        clock.now = .4
        auto.update(Observation(replace(board, seen=.4), bank=True))
        first_actual = auto.next_plan(.4)
        self.assertFalse(first_actual.retry)
        self.assertEqual(first_actual.discard, first.discard)
        self.assertTrue(auto.execute(first_actual, mouse))
        auto.record_attempt(first_actual)
        clock.now = 1.2
        auto.update(Observation(replace(board, seen=1.2), bank=True))
        retry = auto.next_plan(1.2)
        self.assertTrue(retry.retry)
        self.assertEqual(retry.discard, first.discard)

    def test_elapsed_turn_clicks_when_fresh_and_then_verifies_the_river(self):
        auto = AutoDiscard(threading.Event(), random.Random(5))
        auto.enabled.set()
        board = board_for_test()
        token = (*board.round_key, 68, ())
        auto.update(Observation(turn=token, seen=0))
        self.assertIsNone(auto.next_plan(0))
        self.assertIsNone(auto.next_plan(5.01))
        auto.update(Observation(replace(board, expires=8, seen=6), turn=token, seen=6))
        plan = auto.next_plan(6)
        self.assertAlmostEqual(plan.deadline, 6.18)
        auto.awaiting = plan
        auto.update(Observation(round_key=board.round_key, river=(plan.discard.tile,)))
        self.assertIsNone(auto.next_plan(6.5))
        self.assertIsNone(auto.awaiting)
        self.assertEqual(auto.notice, '已确认打出 ' + plan.discard.tile)

    def test_verified_retry_keeps_same_discard_and_uses_one_new_frame(self):
        auto = AutoDiscard(threading.Event(), random.Random(5))
        auto.enabled.set()
        board = board_for_test(expires=12)
        auto.update(Observation(board, bank=True))
        first = auto.next_plan(0)
        auto.retry = (board.turn, .5, first.discard)
        self.assertIsNone(auto.next_plan(.6))
        changed_rankings = (Discard(first.discard.tile, 17, first.discard.tsumogiri), Discard("5mr", 83))
        fresh = replace(board, seen=.6, expires=.73, choices=changed_rankings)
        auto.update(Observation(fresh))
        retry = auto.next_plan(.61)
        self.assertTrue(retry.retry)
        self.assertEqual(retry.discard.tile, first.discard.tile)
        self.assertLess(retry.deadline, fresh.expires)
        auto.retry = None
        self.assertIsNone(auto.next_plan(1.6))

    def test_reach_uses_a_legal_bright_tile_and_needs_the_same_turn(self):
        clock = SimulatedClock()
        auto = AutoDiscard(clock, random.Random(5), clock)
        mouse = SimulatedMouse(clock)
        auto.enabled.set()
        board = board_for_test()
        scope = (*board.round_key, 68, ())
        controls = Controls(scope, board.frame_size, 0, 2, {"reach": (.53, .76)}, board.cards,
                            board.boxes, board.drawn, (), ())
        choices = (Discard("5mr", 65), Discard("5m", 30, True))
        previous = Action("reach", replace(controls, scope=(*scope, None)), (.53, .76), reaches=choices)
        auto.update(Observation(controls=controls, action=previous))
        plan = auto.next_plan(0)
        self.assertIsInstance(plan, ButtonPlan)
        self.assertLess(plan.deadline, .2)
        self.assertTrue(auto.execute(plan, mouse))
        auto.pending_action = (previous, clock.now)
        current = replace(controls, seen=.8)
        self.assertIsNone(auto.follow_action(current))
        self.assertIsNone(auto.follow_action(replace(current, buttons={}, reach_slots=())))
        current = replace(current, buttons={}, reach_slots=(2,))
        self.assertIsNone(auto.follow_action(replace(current, scope=(*board.round_key, 67, ()))))
        auto.update(Observation(controls=current))
        clock.now = .8
        followup = auto.next_plan(clock.now)
        self.assertEqual(followup.action.tiles, ("5m",))
        self.assertTrue(auto.execute(followup, mouse))
        self.assertEqual(mouse.clicks[-1][1], (440, 1035))
        self.assertLess(mouse.positions[-1][1], 970)

    def test_reach_prefers_the_highest_model_choice_among_multiple_highlights(self):
        auto = AutoDiscard(threading.Event())
        board = board_for_test()
        scope = (*board.round_key, 68, ())
        controls = Controls(scope, board.frame_size, 1, 4, {}, board.cards, board.boxes, board.drawn,
                            (0, 1, 2), ())
        first = Discard("P", 89)
        red = Discard("5mr", 7)
        normal = Discard("5m", 4, True)
        previous = Action("reach", replace(controls, scope=(*scope, None)), (.53, .76),
                          reaches=(first, red, normal))
        auto.pending_action = (previous, .2)

        choice = auto.follow_action(controls)
        self.assertEqual(choice.tiles, ("5mr",))
        self.assertEqual(choice.target, board.point(red))
        choice = auto.follow_action(replace(controls, reach_slots=(0, 2)))
        self.assertEqual(choice.target, board.point(normal))
        self.assertIsNone(auto.follow_action(replace(controls, reach_slots=())))

    def test_kan_selection_handles_representatives_backs_and_one_valid_highlight(self):
        auto = AutoDiscard(threading.Event())
        board = board_for_test()
        scope = (*board.round_key, 68, ())
        current = Controls(scope, board.frame_size, 1, 4, {}, board.cards, board.boxes,
                           board.drawn, (), ())
        initial = replace(current, scope=(*scope, None))
        quad = ("5m", "5m", "5m", "5mr")
        previous = Action("kan", initial, (.50, .76), quad)
        auto.pending_action = (previous, .2)
        for group in (quad, ("5m",), ("?", "5m", "5m", "?")):
            with self.subTest(group=group):
                choices = ((("8m",), (.4, .74)), (group, (.6, .74)))
                self.assertEqual(auto.follow_action(replace(current, groups=choices)).target, (.6, .74))
        wrong = ((("5m", "5m", "5m", "5m"), (.6, .74)),)
        self.assertIsNone(auto.follow_action(replace(current, groups=wrong)))
        self.assertIsNone(auto.follow_action(replace(current, groups=((("?",) * 4, (.6, .74)),))))
        self.assertEqual(auto.follow_action(replace(current, kan_slots=(1,))).tiles, ("5mr",))

    def test_added_kan_only_requires_the_added_tile_in_concealed_hand(self):
        board = board_for_test()
        scope = (*board.round_key, 68, ())
        cards = ("5mr", "6p", "8s")
        control = Controls(scope, board.frame_size, 1, 4, {"kan": (.53, .76)}, cards, board.boxes,
                           "8s", (), ())
        position = SimpleNamespace(actor=0, remaining=68, phase="discard", hand=tuple(sorted(cards)))
        advice = SimpleNamespace(action_choice={"type": "kakan", "pai": "5m", "consumed": ["5m"] * 3},
                                 action_phase="discard", tracker=SimpleNamespace(synchronized=True, position=position))
        added_kan = selected_button({}, advice, control, True, {})
        self.assertEqual(added_kan.tiles, ("5mr",))
        self.assertEqual(added_kan.option_tiles, ("5m", "5m", "5m", "5mr"))

    def test_closed_and_open_kan_verify_four_copies_from_the_correct_source(self):
        board = board_for_test()
        scope = (*board.round_key, 68, ())
        closed = ("5m",) * 4
        control = Controls(scope, board.frame_size, 1, 4, {"kan": (.53, .76)}, closed, (), None, (), ())
        position = SimpleNamespace(actor=0, phase="discard", hand=closed)
        advice = SimpleNamespace(action_choice={"type": "ankan", "consumed": ["5m", "5m", "5m", "5mr"]},
                                 action_phase="discard", tracker=SimpleNamespace(synchronized=True, position=position))
        action = selected_button({}, advice, control, True, {})
        self.assertEqual(action.tiles, closed)
        self.assertIsNone(selected_button({}, advice, replace(control, cards=closed[:-1]), True, {}))

        advice.action_choice = {"type": "daiminkan", "pai": "5mr", "consumed": ["5m"] * 3, "target": 1}
        advice.action_phase, advice.action_target = "reaction", ("right", "5mr")
        control = replace(control, cards=closed[:-1])
        reading = {"reaction_prompt": True}
        rivers = {"right": [{"pai": "5mr"}]}
        opened = selected_button(reading, advice, control, False, rivers)
        self.assertEqual(opened.tiles, closed[:-1])
        self.assertEqual(opened.control.scope[-1], ("right", 1, "5mr"))
        self.assertIsNone(selected_button(reading, advice, control, False, {"right": [{"pai": "5p"}]}))

    def test_meld_selection_clicks_the_matched_group_and_ignores_ambiguous_groups(self):
        auto = AutoDiscard(threading.Event())
        board = board_for_test()
        scope = (*board.round_key, 68, ())
        control = Controls(scope, board.frame_size, 1, 4, {}, (), (), None, (),
                           ((["2s", "3s"], (.60, .77)), (["4s", "5s"], (.73, .77))))
        previous = Action("chi", replace(control, scope=(*scope, ("left", 3, "3s"))), (.53, .76), ("4s", "5s"))
        auto.pending_action = (previous, .2)
        self.assertEqual(auto.follow_action(control).target, (.73, .77))
        alternatives = ((("4s", "5sr"), (.61, .77)), (("4s", "5s"), (.78, .77)), (("2s", "3s"), (.88, .77)))
        self.assertEqual(auto.follow_action(replace(control, groups=alternatives)).target, (.78, .77))
        self.assertIsNone(auto.follow_action(replace(control, groups=(*control.groups, (["4s", "5s"], (.88, .77))))))

    def test_chi_choice_panel_occluding_river_keeps_pending_action_and_clicks_group(self):
        hand = "1m 2m 3m 4m 6m 2p 3p 4p 3s 4s 5s 6s F".split()
        opening = {**gap_opening(hand), "dealer": "self"}
        chi_choice = candidate("chi", "吃", 82.1, "5s", ("3s", "4s"))
        chi_choice["mjai"].update(actor=0, target=3)
        advice = AdviceSession(
            lambda history: [chi_choice, candidate("none", "跳过", 17.7)]
            if history[-1]["type"] == "dahai" and history[-1]["actor"] == 3
            else [candidate("dahai", "切 1m", 95, "1m")],
            {},
            evaluate_snapshot=lambda _r: [{"label": "跳过", "detail": "可选"}],
        )
        advice.update(opening)
        advice.update({**opening, "remaining_tiles": 69, "drawn": "1m", "drawn_slot": True, "active_seat": "self"})
        after_own = {**opening, "remaining_tiles": 69, "rivers": rivers("1m", "", "", "")}
        advice.update(after_own)
        advice.update({**opening, "remaining_tiles": 68, "rivers": rivers("1m", "9p", "", "")})
        advice.update({**opening, "remaining_tiles": 67, "rivers": rivers("1m", "9p", "9s", "")})
        prompt_frame = {
            **opening, "remaining_tiles": 66, "captured_ns": 10**9, "frame_size": (1920, 1080),
            "active_seat": "left", "reaction_prompt": True, "rivers": rivers("1m", "9p", "9s", "5s"),
            "action_buttons": {"chi": (.53, .76), "none": (.68, .76)},
        }
        status, options = advice.update(prompt_frame)
        self.assertEqual(status, "副露选择")
        self.assertFalse(advice.snapshot_active)

        clock = SimulatedClock()
        mouse = SimulatedMouse(clock)
        auto = AutoDiscard(clock, clock=clock)
        auto.enabled.set()
        obs1 = make_observation(prompt_frame, advice, pending_confirmation=False, now=0, captured_now=10**9)
        auto.update(obs1)
        plan1 = auto.next_plan(0)
        self.assertIsInstance(plan1, ButtonPlan)
        self.assertEqual(plan1.action.kind, "chi")
        self.assertTrue(auto.execute(plan1, mouse))
        auto.pending_action = (plan1.action, clock.now)

        # Choice panel opens and occludes our own river tile to None.
        panel_rivers = {**rivers("1m", "9p", "9s", "5s"), "self": [{"pai": None, "riichi": False}]}
        panel_frame = {
            **prompt_frame, "captured_ns": 2 * 10**9, "status": "inconclusive", "checks": ["unread_tiles"],
            "rivers": panel_rivers, "action_buttons": {},
            "call_groups": ((("3s", "4s"), (.60, .77)), (("4s", "6s"), (.73, .77))),
        }
        status2, options2 = advice.update(panel_frame)
        self.assertEqual(status2, "副露选择")
        self.assertFalse(advice.snapshot_active)
        self.assertEqual(options2, options)
        clock.now = 1.0
        obs2 = make_observation(panel_frame, advice, pending_confirmation=False, now=1.0, captured_now=2 * 10**9)
        auto.update(obs2)
        plan2 = auto.next_plan(1.0)
        self.assertIsInstance(plan2, ButtonPlan)
        self.assertTrue(plan2.action.follows)
        self.assertEqual(plan2.action.target, (.60, .77))

    def test_duplicate_tile_with_tsumogiri_and_no_draw_slot_is_clickable(self):
        board = replace(
            board_for_test(),
            cards=("3p", "8s", "8s", "4s", "5s", "6s", "7s", "9s"),
            boxes=tuple((200 + i * 90, 945, 275 + i * 90, 1065) for i in range(8)),
            drawn=None,
            choices=(Discard("8s", 51.8, tsumogiri=True), Discard("3p", 48.2, tsumogiri=False)),
        )
        self.assertIsNotNone(board.point(board.choices[0]))

    def test_phantom_hora_without_skip_or_legal_win_does_not_freeze_discard(self):
        hand = "1m 2m 3m 4m 6m 7p 8p 1s 2s 4s F F C".split()
        opening = gap_opening(hand)
        advice = AdviceSession(lambda _h: [candidate("dahai", "切 二万", 93.6, "2m")], {})
        advice.update(opening)
        turn = {
            **opening, "remaining_tiles": 69, "captured_ns": 10**9, "frame_size": (1920, 1080),
            "active_seat": "self", "drawn": "9m", "drawn_slot": True,
            "hand_reference_size": (1920, 1080),
            "hand_boxes": [(200 + i * 90, 945, 275 + i * 90, 1065) for i in range(14)],
            "action_buttons": {"hora": (.53, .77)}, "win_button_verified": False,
        }
        self.assertEqual(advice.update(turn)[0], "你的出牌回合")
        obs = make_observation(turn, advice, pending_confirmation=False, now=0, captured_now=10**9)
        self.assertIsNone(obs.blocked)
        self.assertIsNotNone(obs.board)
        self.assertEqual(obs.board.choices[0].tile, "2m")

    def test_reach_pending_action_survives_transient_river_misread_and_truncation(self):
        clock = SimulatedClock()
        auto = AutoDiscard(clock, random.Random(5), clock)
        auto.enabled.set()
        board = board_for_test()
        scope = (*board.round_key, ("1m", "2p", "3s"))
        controls = Controls(scope, board.frame_size, 0, 2, {"reach": (.53, .76)}, board.cards,
                            board.boxes, board.drawn, (), ())
        choices = (Discard("5mr", 78.1), Discard("5m", 9.4, True))
        previous = Action("reach", replace(controls, scope=(*scope, None)), (.53, .76), reaches=choices)
        auto.pending_action = (previous, 0.0)

        # Frame 1 after clicking reach: transient river misread (more_than_four_copies) & no reach_slots yet.
        misread = replace(controls, scope=(*board.round_key, ("1m", "9p", "3s")), seen=.3, expires=2.0,
                          buttons={}, reach_slots=())
        auto.update(Observation(controls=misread))
        clock.now = .3
        self.assertIsNone(auto.next_plan(.3))
        self.assertIsNotNone(auto.pending_action)

        # Frame 2: reach picker highlights legal discard tiles even if river is truncated by animation.
        picker = replace(controls, scope=(*board.round_key, ("1m",)), seen=.6, expires=2.0,
                         buttons={}, reach_slots=(1, 2))
        auto.update(Observation(controls=picker))
        clock.now = .6
        followup = auto.next_plan(.6)
        self.assertIsInstance(followup, ButtonPlan)
        self.assertTrue(followup.action.follows)
        self.assertEqual(followup.action.tiles, ("5mr",))

        # A brand-new discard added to our river does invalidate pending_action.
        auto.pending_action = (previous, 0.0)
        new_discard = replace(controls, scope=(*board.round_key, ("1m", "2p", "3s", "5mr")), seen=.9, expires=2.0,
                              buttons={}, reach_slots=(1,))
        auto.update(Observation(controls=new_discard))
        clock.now = .9
        self.assertIsNone(auto.next_plan(.9))
        self.assertIsNone(auto.pending_action)

    def test_chi_choice_panel_truncating_own_river_and_red_five_fallback(self):
        auto = AutoDiscard(threading.Event())
        auto.enabled.set()
        board = board_for_test()
        scope = (*board.round_key, ("1m", "2p", "3s", "4m", "5m", "6m", "7m"))
        base_control = Controls(scope, board.frame_size, 0, 2, {"chi": (.53, .76), "none": (.68, .76)},
                                (), (), None, (), ())
        previous = Action("chi", replace(base_control, scope=(*scope, ("left", 11, "4p"))),
                          (.53, .76), ("3p", "5pr"))
        auto.pending_action = (previous, 0.0)

        # Choice panel truncates own river row 2 AND thumbnail OCR reads 5pr as 5p.
        truncated_scope = (*board.round_key, ("1m", "2p", "3s", "4m", "5m", "6m"))
        panel_control = Controls(truncated_scope, board.frame_size, .6, 2.5, {}, (), (), None, (),
                                 ((("3p", "5p"), (.60, .77)), (("5p", "6p"), (.73, .77))))
        auto.update(Observation(controls=panel_control))
        plan = auto.next_plan(.6)
        self.assertIsInstance(plan, ButtonPlan)
        self.assertTrue(plan.action.follows)
        self.assertEqual(plan.action.target, (.60, .77))

        # Ambiguous base-tile fallback (two distinct positions both reading 3p+5p) must NOT guess.
        auto.pending_action = (previous, 0.0)
        ambiguous = replace(panel_control, groups=((("3p", "5p"), (.60, .77)), (("3p", "5p"), (.73, .77))))
        self.assertIsNone(auto.follow_action(ambiguous))

    def test_awaiting_discard_waits_for_none_river_tile_before_confirming(self):
        auto = AutoDiscard(threading.Event(), random.Random(5))
        auto.enabled.set()
        board = board_for_test()
        auto.update(Observation(board, bank=True))
        plan = auto.next_plan(0)
        auto.awaiting = plan
        auto.retry = (board.turn, 1.0, plan.discard)

        # First landing frame has None tile face -> do not emit "牌河已变化", clear retry, wait.
        auto.update(Observation(round_key=board.round_key, river=(None,)))
        self.assertIsNone(auto.next_plan(.3))
        self.assertIsNotNone(auto.awaiting)
        self.assertIsNone(auto.retry)
        self.assertNotEqual(auto.notice, "牌河已变化")

        # Next frame settles to the expected tile -> confirm cleanly.
        auto.update(Observation(round_key=board.round_key, river=(plan.discard.tile,)))
        self.assertIsNone(auto.next_plan(.5))
        self.assertIsNone(auto.awaiting)
        self.assertEqual(auto.notice, "已确认打出 " + plan.discard.tile)

    def test_auto_tsumo_with_win_switch_shows_waiting_notice(self):
        hand = "1m 2m 3m 4m 6m 7p 8p 1s 2s 4s F F C".split()
        opening = gap_opening(hand)
        tsumo = candidate("hora", "自摸", 100.0)
        advice = AdviceSession(lambda _h: [tsumo], {})
        advice.update(opening)
        turn = {
            **opening, "remaining_tiles": 69, "captured_ns": 10**9, "frame_size": (1920, 1080),
            "active_seat": "self", "drawn": "9m", "drawn_slot": True,
            "hand_reference_size": (1920, 1080),
            "hand_boxes": [(200 + i * 90, 945, 275 + i * 90, 1065) for i in range(14)],
            "auto_win_switch": {"point": (.10, .90), "on": True},
        }
        advice.update(turn)
        obs = make_observation(turn, advice, pending_confirmation=False, now=0, captured_now=10**9)
        self.assertEqual(obs.blocked, "等待客户端自动和牌")

    def test_phantom_hora_alongside_skip_allows_model_skip_when_no_legal_win(self):
        hand = "1m 2m 3m 4m 6m 7p 8p 2s 3s 4s F F C".split()
        opening = {**gap_opening(hand), "dealer": "left"}
        skip = candidate("none", "跳过", 100.0)
        chi = candidate("chi", "吃", 0.0, "4s", ("2s", "3s"))
        chi["mjai"].update(actor=0, target=3)
        advice = AdviceSession(lambda _h: [skip, chi], {})
        advice.update(opening)
        prompt = {
            **opening, "remaining_tiles": 69, "captured_ns": 10**9, "frame_size": (1920, 1080),
            "active_seat": "left", "reaction_prompt": True, "rivers": rivers("", "", "", "4s"),
            "action_buttons": {"none": (.68, .76), "hora": (.53, .76)}, "win_button_verified": False,
        }
        self.assertEqual(advice.update(prompt)[0], "副露选择")
        obs = make_observation(prompt, advice, pending_confirmation=False, now=0, captured_now=10**9)
        self.assertIsNone(obs.blocked)
        self.assertIsNotNone(obs.action)
        self.assertEqual(obs.action.kind, "none")

    def test_action_buttons_ignores_uniform_green_felt_ghost_in_upper_row(self):
        import numpy as np
        from PIL import Image
        from reaction_prompt import action_buttons

        # Uniform dark neutral background with a fake skip anchor matched via patch.
        arr = np.full((1080, 1920, 3), 30, dtype=np.uint8)
        ax, ay = 1300, 810
        # Real chi button at row=0, col=1 (cx=1015, cy=810): bright text + green body below dark strip.
        cx, cy = ax - 285, ay
        arr[cy - 40:cy + 15, cx - 40:cx + 60] = (230, 230, 230)  # bright lettering
        arr[cy - 5:cy + 40, cx + 32:cx + 80] = (40, 140, 70)     # green chi ribbon (above strip stays dark=30)
        # Ghost in upper row (row=1, col=1): white river tile + UNIFORM green table felt both above & below.
        gx, gy = ax - 285, ay - 129
        arr[gy - 62:gy + 44, gx - 90:gx + 123] = (40, 130, 65)   # uniform green table mat everywhere
        arr[gy - 40:gy + 10, gx - 40:gx + 20] = (235, 235, 235)  # white river tile passing bright check
        img = Image.fromarray(arr)
        with unittest.mock.patch("reaction_prompt.find_skip", return_value=(ax, ay)):
            detected = action_buttons(img, [np.ones((10, 10), dtype=bool)])
        self.assertEqual(set(detected.keys()), {"none", "chi"})

    def test_west_round_disables_client_auto_win_like_south_four(self):
        from auto_discard import WinSwitch

        auto = AutoDiscard(threading.Event())
        auto.enabled.set()
        west_switch = WinSwitch(1, "西1局", (1920, 1080), (.02, .57), True, 0.0, 5.0)
        req = auto.win_switch_request(Observation(win_switch=west_switch), 0.5)
        self.assertIsNotNone(req)
        self.assertFalse(req[1])  # desired=False in West round

        south_three = WinSwitch(1, "南3局", (1920, 1080), (.02, .57), False, 0.0, 5.0)
        req2 = auto.win_switch_request(Observation(win_switch=south_three), 0.5)
        self.assertIsNotNone(req2)
        self.assertTrue(req2[1])  # desired=True in South 3


if __name__ == '__main__':
    unittest.main()
