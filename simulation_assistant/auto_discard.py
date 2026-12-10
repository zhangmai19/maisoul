"""Schedule discards and round confirmations from verified frames."""

from collections import deque
from dataclasses import dataclass, replace
import math
import random
import threading
import time

from round_tracker import SEATS, discard_context_matches, empty_opening_table, post_call_forbidden, post_call_turn

MAX_FRAME_AGE = 1.65
RETRY_VERIFY = .16
SWITCH_VERIFY = .50
RETRY_MOVE = .09
ACTION_MOVE = .15
ACTION_NAMES = {"none": "跳过", "chi": "吃", "pon": "碰", "kan": "杠", "reach": "立直", "hora": "和牌"}
MOVE_TIME = .18
MOTION_LEAD = .25
WAITING_FOR_MODEL = "等待本巡模型建议 · 向听仅供参考"
SOUTH_FOUR = "南4局"
ROUND_NAMES = {f"{wind}{number}局" for wind in "东南西北" for number in range(1, 5)}


def is_all_last_round(round_name):
    """South 4 and sudden-death West rounds require Mortal to evaluate whether to win or pass."""
    return bool(round_name and (round_name == SOUTH_FOUR or round_name.startswith("西")))


def cursor_path(origin, destination, rect, steps):
    x, y = origin
    end_x, end_y = destination
    left, top, width, height = rect
    dx, dy = end_x - x, end_y - y
    distance = math.hypot(dx, dy)
    mid_x, mid_y = (x + end_x) / 2, (y + end_y) / 2
    control_x, control_y = mid_x, mid_y
    if distance:
        normal_x, normal_y = -dy / distance, dx / distance
        toward_center = (left + width / 2 - mid_x) * normal_x + (top + height / 2 - mid_y) * normal_y
        bend = math.copysign(min(distance * .22, height * .04), toward_center)
        control_x += bend * normal_x
        control_y += bend * normal_y
        control_x = min(max(control_x, min(left, x)), max(left + width - 1, x))
        control_y = min(max(control_y, min(top, y)), max(top + height - 1, y))

    for step in range(1, steps):
        fraction = step / steps
        t = fraction**3 * (10 + fraction * (-15 + 6 * fraction))
        u = 1 - t
        yield (round(u * u * x + 2 * u * t * control_x + t * t * end_x),
               round(u * u * y + 2 * u * t * control_y + t * t * end_y))
    yield destination


@dataclass(frozen=True)
class Discard:
    tile: str
    score: float
    tsumogiri: bool = False


def choose_discard(options, rng):
    ranked = sorted((option for option in options if math.isfinite(option.score) and 0 < option.score <= 100),
                    key=lambda option: -option.score)[:3]
    if not ranked:
        return None
    best = ranked[0]
    if best.score >= 80:
        return best
    cutoff = round(best.score - 15, 1)  # Mortal reports scores to one decimal place.
    close = [option for option in ranked if option.score >= cutoff]
    if len(close) == 3:
        return rng.choice(close)
    if len(close) == 2:
        return close[1] if rng.random() < .60 else close[0]
    return best


@dataclass(frozen=True)
class Board:
    window: int
    round_key: tuple
    turn: tuple
    expires: float
    frame_size: tuple
    cards: tuple
    boxes: tuple
    drawn: str | None
    choices: tuple
    seen: float = 0.
    decision: tuple | None = None

    def point(self, choice):
        if choice.tsumogiri:
            if self.cards and self.drawn == choice.tile and self.cards[-1] == self.drawn:
                index = len(self.cards) - 1
            elif self.drawn is None and choice.tile in self.cards:
                # Without a separated draw slot (e.g. post-call or sorted hand), all copies are identical.
                index = self.cards.index(choice.tile)
            else:
                return None
        else:
            standing = self.cards[:-1] if self.drawn else self.cards
            if choice.tile in standing:
                index = standing.index(choice.tile)
            elif self.drawn == choice.tile and self.cards[-1] == choice.tile:
                # Mortal can leave the draw flag unset after an inferred history. The only visual copy is unambiguous.
                index = len(self.cards) - 1
            else:
                return None
        left, top, right, bottom = self.boxes[index]
        return (left + right) / (2 * self.frame_size[0]), (top + bottom) / (2 * self.frame_size[1])


@dataclass(frozen=True)
class Settlement:
    window: int
    frame_size: tuple
    captured: int
    expires: float
    point: tuple
    layout: bytes
    seen: float = 0.

    def same_screen(self, other):
        if other is None or self.window != other.window:
            return False
        # Ignore local animation and brightness changes, including the countdown inside the button.
        difference = sum(abs(left - right) for left, right in zip(self.layout, other.layout))
        return difference < 16 * len(self.layout)


@dataclass(frozen=True)
class Controls:
    scope: tuple
    frame_size: tuple
    seen: float
    expires: float
    buttons: dict
    cards: tuple
    boxes: tuple
    drawn: str | None
    reach_slots: tuple
    groups: tuple
    kan_slots: tuple = ()

    @property
    def window(self):
        return self.scope[0]


@dataclass(frozen=True)
class Action:
    kind: str
    control: Controls
    target: tuple
    tiles: tuple = ()
    reaches: tuple = ()
    follows: bool = False
    park_top: float | None = None
    option_tiles: tuple = ()
    label: str | None = None

    @property
    def key(self):
        # The source discard is part of a reaction key even when a call leaves the wall count unchanged.
        return ("selection" if self.follows else "button", self.kind, *self.control.scope)


@dataclass(frozen=True)
class WinSwitch:
    window: int
    round_name: str | None
    frame_size: tuple
    point: tuple
    on: bool
    seen: float
    expires: float


@dataclass(frozen=True)
class LeftReaction:
    round_key: tuple
    river_lengths: tuple
    meld_counts: tuple
    tile: str

    def leads_to(self, board):
        if board.round_key != self.round_key or board.decision is None:
            return False
        rivers, melds = board.decision[5:7]
        return (tuple(map(len, rivers)) == self.river_lengths and tuple(map(len, melds)) == self.meld_counts
                and rivers[-1][-1][0] == self.tile)


@dataclass(frozen=True)
class Observation:
    board: Board | None = None
    round_key: tuple | None = None
    river: tuple | None = None
    settlement: Settlement | None = None
    new_deal: bool = False
    turn: tuple | None = None
    seen: float = 0.
    bank: bool = False
    controls: Controls | None = None
    action: Action | None = None
    blocked: str | None = None
    win_switch: WinSwitch | None = None
    win_prompt: bool = False
    after_call: bool = False
    left_reaction: LeftReaction | None = None


def selected_button(reading, advice, control, own_turn, rivers, *, decline_tsumo=False, repaired=None):
    choice = getattr(advice, "action_choice", None)
    if not choice or not control.buttons:
        return None
    kind = choice["type"]
    button = "kan" if kind in {"ankan", "kakan", "daiminkan"} else kind
    if decline_tsumo:
        button = "none"
    point = control.buttons.get(button)
    if button not in ACTION_NAMES or point is None or len(point) != 2 or not all(0 < value < 1 for value in point):
        return None
    river_anchor = None
    consumed = tuple(sorted(choice.get("consumed", ())))
    tiles = (choice["pai"],) if kind == "kakan" else consumed
    if advice.action_phase == "reaction":
        target = advice.action_target
        if not target or not reading.get("reaction_prompt"):
            return None
        seat, tile = target
        river = rivers.get(seat, ())
        public_tile = river[-1].get("pai") if river else None
        if river and public_tile is None and repaired:
            recovered = repaired.get("rivers", {}).get(seat, ())
            if len(recovered) == len(river):
                public_tile = recovered[-1].get("pai")
        if public_tile is None or public_tile != tile or choice.get("target", SEATS.index(seat)) != SEATS.index(seat):
            return None
        if kind not in {"none", "hora"} and choice.get("pai") != tile:
            return None
        river_anchor = (seat, len(river), tile)
    else:
        position = advice.tracker.position
        if (not own_turn or not advice.tracker.synchronized or position is None or position.actor != 0
                or position.phase != "discard" or None in control.cards
                or tuple(sorted(control.cards)) != position.hand or (kind == "reach" and not advice.reach_candidates)):
            return None
    option = ()
    if button == "kan":
        if not tiles or None in control.cards:
            return None
        base = tiles[0].removesuffix("r")
        own = tuple(sorted(tile for tile in control.cards if tile.removesuffix("r") == base))
        needed = {"ankan": 4, "kakan": 1, "daiminkan": 3}[kind]
        if len(own) != needed or any(tile.removesuffix("r") != base for tile in tiles):
            return None
        tiles = own
        if kind == "kakan":
            pon = next((tuple(group["tiles"]) for group in reading.get("melds", {}).get("self", ())
                        if group["type"] == "pon" and len(group["tiles"]) == 3
                        and all(tile and tile.removesuffix("r") == base for tile in group["tiles"])), consumed)
            option = tuple(sorted((*pon, *tiles)))
    elif tiles and any(control.cards.count(tile) < tiles.count(tile) for tile in set(tiles)):
        return None
    label = None
    if button == "hora":
        label = "荣和" if advice.action_phase == "reaction" else "自摸"
    action = Action(button, control, tuple(point), tiles, advice.reach_candidates if button == "reach" else (),
                    option_tiles=option, label=label)
    return replace(action, control=replace(control, scope=(*control.scope, river_anchor)))


def winning_button(reading, advice, control, own_turn, rivers):
    point = control.buttons.get("hora")
    if point is None or len(point) != 2 or not all(0 < value < 1 for value in point):
        return None
    self_draw = own_turn or bool(reading.get("drawn_slot"))
    if not reading.get("win_button_verified"):
        choice = getattr(advice, "win_choice", None) or getattr(advice, "action_choice", None) or {}
        if choice.get("type") != "hora":
            return None
        phase = advice.action_phase
        if phase == "reaction":
            target = advice.action_target
            if not reading.get("reaction_prompt") or not target:
                return None
            seat, tile = target
            river = rivers.get(seat, ())
            if not river or river[-1].get("pai") != tile:
                return None
            self_draw = False
        elif phase != "discard" or not self_draw or not advice.tracker.synchronized:
            return None
    label = "自摸" if self_draw else ("和牌" if reading.get("drawn_slot") is None and not rivers else "荣和")
    marker = (label, tuple(len(rivers.get(seat, ())) for seat in SEATS))
    return Action("hora", replace(control, scope=(*control.scope, marker)), tuple(point), label=label)


def make_observation(reading, advice, *, pending_confirmation, now, captured_now):
    window = reading.get("source_hwnd")
    tracker = getattr(advice, "tracker", None)
    repaired = getattr(tracker, "reading", None)
    current_reading = (repaired and repaired.get("captured_ns") == reading.get("captured_ns")
                       and repaired.get("source_hwnd") == window)
    if current_reading:
        reading = {**reading, **{field: repaired.get(field)
                                 for field in ("round", "honba", "dealer", "remaining_tiles")}}
    round_key = (window, reading.get("round"), reading.get("honba"), reading.get("dealer"))
    rivers = reading.get("rivers", {})
    river = rivers.get("self")
    public_river = tuple(entry.get("pai") for entry in river) if river is not None else None
    status = reading.get("status")
    new_deal = status == "visible" and empty_opening_table(reading)
    observation = Observation(round_key=round_key, river=public_river, new_deal=new_deal)
    capture_time = reading.get("captured_ns")
    if not window or not capture_time:
        return observation
    age = (captured_now - capture_time) / 1e9
    if age < 0:
        return observation
    frame_size = tuple(reading.get("frame_size") or ())
    if len(frame_size) != 2 or min(frame_size) <= 0:
        return observation
    expires, seen = now + MAX_FRAME_AGE - age, now - age
    if status == "settlement" and now <= expires:
        button = reading["settlement"]
        settlement = Settlement(window, frame_size, capture_time, expires, tuple(button["point"]), bytes.fromhex(button["layout"]), seen)
        return replace(observation, settlement=settlement)
    round_name = round_key[1] if round_key[1] in ROUND_NAMES else None
    switch = reading.get("auto_win_switch")
    if switch is not None and now <= expires:
        observation = replace(observation, win_switch=WinSwitch(
            window, round_name, frame_size, tuple(switch["point"]), switch["on"], seen, expires))
    if status not in {"visible", "inconclusive"} and not (status == "unavailable" and reading.get("win_button_verified")):
        return replace(observation, blocked="缺少本局身份或本人牌河")

    active = reading.get("active_seat")
    hand = tuple(reading.get("hand") or ())
    drawn = reading.get("drawn")
    after_call = post_call_turn(reading)
    own_turn = active == "self" or (active is None and reading.get("drawn_slot") and drawn) or after_call
    position = getattr(tracker, "position", None)
    if (not own_turn and current_reading and tracker.synchronized and position and reading.get("turn_clock")
            and reading.get("drawn_slot") and drawn and position.actor == 0 and position.phase == "discard"
            and position.last_draw == drawn and not reading.get("reaction_prompt")):
        own_turn = True
    if after_call and current_reading and tracker.synchronized and tracker.position is not None:
        after_call = tracker.position.actor == 0 and tracker.position.phase == "discard" and tracker.position.last_draw is None
    cards = hand + ((drawn,) if drawn else ())
    scope = (*round_key, public_river)
    if own_turn:
        observation = replace(observation, turn=scope, seen=seen, bank=bool(reading.get("bank_clock")), after_call=after_call)
    if now > expires:
        return replace(observation, blocked="该帧已过期，等待下一帧")

    boxes = reading.get("hand_boxes") or ()
    normalized = reading.get("hand_reference_size") or ()
    scaled = ()
    if len(normalized) == 2 and min(normalized) > 0 and len(cards) == len(boxes):
        xs, ys = frame_size[0] / normalized[0], frame_size[1] / normalized[1]
        scaled = tuple((l * xs, t * ys, r * xs, b * ys) for l, t, r, b in boxes)
        if any(not (0 <= l < r <= frame_size[0] and 0 <= t < b <= frame_size[1]) for l, t, r, b in scaled):
            scaled = ()
    control = Controls(scope, frame_size, seen, expires, reading.get("action_buttons", {}), cards, scaled, drawn,
                       tuple(reading.get("reach_slots", ())), tuple(reading.get("call_groups", ())),
                       tuple(reading.get("kan_slots", ())))
    observation = replace(observation, controls=control)
    reaction_source = getattr(advice, "action_target", None)
    left_river = rivers.get("left", ())
    left_tile = left_river[-1].get("pai") if left_river else None
    # A visible chi prompt can only refer to the player on our left.
    source_is_left = (reaction_source == ("left", left_tile)
                      or (reaction_source is None and {"chi", "none"} <= control.buttons.keys()))
    melds = reading.get("melds", {})
    if (reading.get("reaction_prompt") and (control.buttons or control.groups) and left_tile and source_is_left
            and None not in round_key and all(seat in rivers and seat in melds for seat in SEATS)):
        observation = replace(observation, left_reaction=LeftReaction(
            round_key, tuple(len(rivers[seat]) for seat in SEATS),
            tuple(len(melds[seat]) for seat in SEATS), left_tile))
    south_four = is_all_last_round(round_name)
    win_choice = getattr(advice, "win_choice", None)
    if south_four and "hora" in control.buttons:
        observation = replace(observation, win_prompt=True)
        if observation.win_switch and observation.win_switch.on:
            return replace(observation, blocked="等待关闭客户端自动和牌")
        if (not current_reading or not tracker.synchronized or not win_choice or not advice.action_choice
                or getattr(advice, "last_decision", None) != tracker.decision_position):
            return replace(observation, blocked="南四等待模型评估和牌")
        discard_instead = advice.action_phase == "discard" and advice.action_choice["type"] == "dahai"
        if not discard_instead or "none" in control.buttons:
            action = selected_button(reading, advice, control, own_turn, rivers, decline_tsumo=discard_instead,
                                     repaired=repaired if current_reading else None)
            return replace(observation, action=action, blocked=None if action else "等待核对模型选择的按钮")
    elif "hora" in control.buttons:
        win = winning_button(reading, advice, control, own_turn, rivers)
        if win is not None:
            observation = replace(observation, win_prompt=True, controls=None)
            if round_name is None:
                return replace(observation, blocked="等待确认局数")
            if observation.win_switch and observation.win_switch.on:
                return replace(observation, blocked="客户端自动和牌已开启")
            return replace(observation, controls=control, action=win)
        phantom_win = (
            not reading.get("win_button_verified")
            and current_reading and tracker is not None and tracker.synchronized
            and getattr(advice, "last_decision", None) == tracker.decision_position
            and win_choice is None
        )
        if not phantom_win:
            return replace(observation, blocked="等待核对和牌按钮")
    if advice is None or None in round_key or public_river is None:
        return replace(observation, blocked="缺少本局身份或本人牌河")
    observation = replace(observation, action=selected_button(reading, advice, control, own_turn, rivers,
                                                              repaired=repaired if current_reading else None))
    if observation.action is not None:
        return observation
    if getattr(advice, "action_phase", None) == "reaction":
        reason = "等待识别副露按钮" if not control.buttons else "无法核对接牌来源或动作"
        return replace(observation, blocked=reason)
    choices = advice.discard_candidates
    if south_four and win_choice:
        choices = choices[:1]
    if not own_turn or reading.get("reaction_prompt"):
        return replace(observation, blocked="等待确认是自己的打牌回合")
    if advice.snapshot_active:
        return replace(observation, blocked=WAITING_FOR_MODEL)
    if pending_confirmation or not cards or not scaled or None in cards or len(cards) % 3 != 2:
        return replace(observation, blocked="本帧手牌或坐标不完整")
    if not choices:
        if win_choice and observation.win_switch and observation.win_switch.on and not south_four:
            return replace(observation, blocked="等待客户端自动和牌")
        return replace(observation, blocked="当前建议没有可点击的弃牌")
    if round_key[3] not in SEATS:
        return replace(observation, blocked="庄家座位不清楚")

    own_melds = reading.get("melds", {}).get("self", ())
    decision = getattr(advice, "last_decision", None)
    synchronized = current_reading and tracker.synchronized and tracker.decision_position == decision
    if (not discard_context_matches(reading, decision, require_public_tiles=not synchronized)
            or tuple(sorted(cards)) != decision[4]
            or any(actual not in (None, expected) for actual, (expected, _) in zip(public_river, decision[5][0]))):
        return replace(observation, blocked="模型建议和本帧手牌或牌河对不上")
    public_river = tuple(tile for tile, _ in decision[5][0])
    observation = replace(observation, turn=(*round_key, public_river))
    if after_call:
        # Chi and pon leave a full standing hand with no draw to click.
        forbidden = post_call_forbidden(own_melds[-1])
        choices = tuple(replace(choice, tsumogiri=False) for choice in choices
                        if choice.tile.removesuffix("r") not in forbidden)
    turn = (*round_key, tuple(sorted(cards)), public_river)
    board = Board(window, round_key, turn, expires, frame_size, cards, scaled, drawn, tuple(choices), seen, decision)
    if not any(board.point(choice) is not None for choice in board.choices):
        return replace(observation, blocked="模型候选没有可核对的手牌位置")
    return replace(observation, board=board)


@dataclass(frozen=True)
class Plan:
    board: Board
    discard: Discard
    deadline: float
    expires: float
    retry: bool = False


@dataclass(frozen=True)
class ButtonPlan:
    action: Action
    deadline: float
    expires: float
    retry: bool = False


@dataclass(frozen=True)
class SettlementPlan:
    screen: Settlement
    deadline: float
    expires: float
    retry: bool = False


@dataclass(frozen=True)
class SwitchPlan:
    switch: WinSwitch
    desired: bool
    automatic: bool
    deadline: float
    expires: float
    retry: bool

    @property
    def key(self):
        return (self.switch.window, self.switch.round_name if self.automatic else None, self.desired, self.automatic)


class AutoDiscard:
    def __init__(self, stop, rng=None, clock=time.monotonic):
        self.stop = stop
        self.enabled = threading.Event()
        self.rng = rng if rng is not None else random.Random()
        self.clock = clock
        self.observation = Observation()
        self.plan = None
        self.settlement_plan = None
        self.clicked_settlement = None
        self.settlement_retry_at = None
        self.switch_attempt = None
        self.owned_win_switches = set()
        self.urgent_turn = None
        self.left_reaction = None
        self.attempted = deque(maxlen=64)
        self.awaiting = None
        self.pending_action = None
        self.retry = None
        self._retry_counts = {}
        self._virtual_mouse = False
        self.deferred = None
        self.pointer_interrupted = False
        self.input_at = None
        self.input_result = None
        self.last_input = None
        self.turn = None
        self.turn_started = None
        self.notice = ""

    def update(self, observation):
        self.observation = observation

    def board_for(self, plan, now):
        board = self.observation.board
        if (board is not None and board.turn == plan.board.turn and now <= board.expires
                and board.cards == plan.board.cards and board.drawn == plan.board.drawn
                and board.decision == plan.board.decision
                and board.frame_size == plan.board.frame_size and self.match_previous(board, plan.discard) is not None):
            return board
        return None

    def next_settlement_plan(self, screen, now):
        if now > screen.expires:
            return None
        if screen.same_screen(self.clicked_settlement):
            if self.settlement_retry_at is None or screen.seen < self.settlement_retry_at:
                return None
            self.settlement_retry_at = None
            return SettlementPlan(self.clicked_settlement, now + ACTION_MOVE, now + ACTION_MOVE + .10, retry=True)
        plan = self.settlement_plan
        if (plan is None or now > plan.expires or not screen.same_screen(plan.screen)
                or screen.frame_size != plan.screen.frame_size):
            plan = self.settlement_plan = SettlementPlan(screen, now + self.rng.uniform(1, 2), now + 2)
            self.notice = "等待确认本局结算"
        if screen.captured > plan.screen.captured and now >= plan.deadline - MOTION_LEAD:
            deadline = max(plan.deadline, now + MOVE_TIME)
            if deadline <= plan.expires:
                self.settlement_plan = None
                return replace(plan, deadline=deadline)
        return None

    @staticmethod
    def hand_selection(previous, current, index):
        before = previous.control
        current_hand = current.cards == before.cards and len(current.boxes) == len(before.cards)
        left, top, right, bottom = (current.boxes if current_hand else before.boxes)[index]
        width, height = current.frame_size
        point = ((left + right) / (2 * width), (top + bottom) / (2 * height))
        park_top = top if previous.kind == "reach" else None
        return Action(previous.kind, current, point, (before.cards[index],), follows=True, park_top=park_top)

    @staticmethod
    def matches_group(previous, group):
        group = tuple(sorted(group))
        wanted = previous.tiles
        anchor = previous.control.scope[-1]
        with_called = tuple(sorted((*wanted, anchor[2]))) if anchor else wanted
        if group in (wanted, with_called, previous.option_tiles):
            return True
        if previous.kind != "kan":
            return False
        visible = tuple(tile for tile in group if tile != "?")
        # A kan uses all four copies. A single representative or a row with backs
        # can identify the unique type, but an entirely visible quad must match exactly.
        base = wanted[0].removesuffix("r")
        return bool(visible and len(visible) < 4 and all(tile.removesuffix("r") == base for tile in visible))

    @staticmethod
    def matches_group_base(previous, group):
        """Fallback matching ignoring red-five tint when chi/pon thumbnails drop redness."""
        if previous.kind not in {"chi", "pon"}:
            return False
        base = lambda tiles: tuple(sorted(tile.removesuffix("r") for tile in tiles))
        target = base(group)
        wanted = previous.tiles
        anchor = previous.control.scope[-1]
        with_called = (*wanted, anchor[2]) if anchor else wanted
        candidates = {base(wanted), base(with_called)}
        if previous.option_tiles:
            candidates.add(base(previous.option_tiles))
        return target in candidates

    @staticmethod
    def same_control_scope(before, current):
        """Keep pending_action alive through panel occlusion or transient river misreads."""
        if len(before) != len(current):
            return False
        for old, new in zip(before[:-1], current[:-1]):
            if old is not None and new is not None and old != new:
                return False
        old_river, new_river = before[-1], current[-1]
        if old_river is None or new_river is None:
            return True
        return len(new_river) <= len(old_river)

    def follow_action(self, current):
        if self.pending_action is None:
            return None
        previous, clicked_at = self.pending_action
        before = previous.control
        if (current is None or current.seen <= clicked_at + .10
                or not self.same_control_scope(before.scope[:-1], current.scope)
                or current.frame_size != before.frame_size or previous.kind in current.buttons):
            return None
        if previous.reaches and before.boxes and current.buttons.keys() <= {"none"}:
            slots = sorted(index for index in current.reach_slots if 0 <= index < len(before.cards))
            for choice in previous.reaches:
                wanted = [index for index in slots if before.cards[index] == choice.tile]
                if wanted:
                    index = wanted[-1] if choice.tsumogiri else wanted[0]
                    return self.hand_selection(previous, current, index)
        elif previous.tiles and current.groups:
            matches = [tuple(point) for group, point in current.groups if self.matches_group(previous, group)]
            if not matches:
                matches = [tuple(point) for group, point in current.groups if self.matches_group_base(previous, group)]
            if matches and all(math.dist(matches[0], point) < .025 for point in matches):
                return Action(previous.kind, current, matches[0], previous.tiles, follows=True)
        elif previous.kind == "kan" and before.scope[-1] is None and before.boxes and not current.buttons:
            wanted = [index for index in current.kan_slots if 0 <= index < len(before.cards)
                      and before.cards[index] in previous.tiles]
            if wanted:
                return self.hand_selection(previous, current, min(wanted))
        return None

    @staticmethod
    def match_previous(board, previous):
        return next((choice for choice in board.choices
                     if (choice.tile, choice.tsumogiri) == (previous.tile, previous.tsumogiri)), None)

    def available_attempt(self, key, seen):
        if self.deferred and self.deferred[0] == key and seen <= self.deferred[1]:
            return False, False
        if key not in self.attempted:
            return True, False
        may_retry = self.retry and self.retry[0] == key and seen >= self.retry[1]
        return bool(may_retry), bool(may_retry)

    def next_button(self, action, now):
        self.plan = None
        allowed, retry = self.available_attempt(action.key, action.control.seen)
        move_time = RETRY_MOVE if retry or action.kind == "hora" else ACTION_MOVE
        if not allowed or action.control.expires < now + move_time or (retry and self.retry[2] != action.tiles):
            return None
        self.attempted.append(action.key)
        label = action.label or ACTION_NAMES[action.kind]
        if action.follows:
            label = "选择" + ("立直牌" if action.kind == "reach" else f"{label}牌组合")
        self.notice = ("补点 " if retry else "执行 ") + label
        return ButtonPlan(action, now + move_time, now + move_time + .10, retry)

    def win_switch_request(self, observation, now):
        switch = observation.win_switch
        if switch is None or switch.expires < now:
            return None
        automatic = self.enabled.is_set()
        if automatic and switch.round_name:
            desired = not is_all_last_round(switch.round_name)
            if desired and self.pending_action:
                return None
        elif not automatic and switch.window in self.owned_win_switches:
            desired = False
        else:
            return None
        if switch.on != desired:
            return switch, desired, automatic
        return None

    def next_switch_plan(self, observation, now):
        switch = observation.win_switch
        attempt = self.switch_attempt
        if (switch and not switch.on and switch.expires >= now
                and (not attempt or attempt[0][0] != switch.window or switch.seen >= attempt[2])):
            self.owned_win_switches.discard(switch.window)
        request = self.win_switch_request(observation, now)
        if request is None:
            if switch and attempt and attempt[0][0] == switch.window and switch.seen >= attempt[2]:
                if switch.on == attempt[0][2]:
                    self.notice = "客户端自动和牌已开启" if switch.on else "客户端自动和牌已关闭"
                self.switch_attempt = None
            return None
        switch, desired, automatic = request
        deadline = now + RETRY_MOVE
        if switch.expires < deadline:
            return None
        plan = SwitchPlan(switch, desired, automatic, deadline, deadline + .10, False)
        if attempt and attempt[0] == plan.key:
            if attempt[1] or switch.seen < attempt[2]:
                return None
            plan = replace(plan, retry=True)
        return plan

    def next_plan(self, now):
        observation = self.observation
        if observation.new_deal:
            self.clicked_settlement = None
            self.settlement_retry_at = None
            self.left_reaction = self.urgent_turn = None
            self._retry_counts.clear()
        if observation.turn and observation.turn != self.turn:
            self.turn, self.turn_started = observation.turn, observation.seen
        if not self.enabled.is_set():
            self.plan = self.awaiting = self.settlement_plan = self.pending_action = self.retry = None
            self._retry_counts.clear()
            self.left_reaction = self.urgent_turn = None
            self.deferred = None
            return self.next_switch_plan(observation, now)
        if observation.settlement:
            self.pending_action = None
            self.plan = self.awaiting = None
            self.left_reaction = self.urgent_turn = None
            return self.next_settlement_plan(observation.settlement, now)
        self.settlement_plan = None
        if observation.left_reaction is not None:
            self.left_reaction = observation.left_reaction
        if observation.action is not None and observation.action.kind == "hora":
            self.pending_action = None
            return self.next_button(observation.action, now)
        switch_plan = self.next_switch_plan(observation, now)
        if switch_plan is not None:
            return switch_plan
        if observation.win_prompt:
            self.pending_action = None
            if observation.action:
                return self.next_button(observation.action, now)
            if observation.blocked:
                self.plan = None
                self.notice = observation.blocked
                return None
        control = observation.controls
        if self.pending_action and control:
            previous, clicked_at = self.pending_action
            called = (previous.kind in {"chi", "pon"} and observation.after_call and observation.board is not None
                      or previous.kind == "kan" and control.boxes and control.cards
                      and len(control.cards) < len(previous.control.cards))
            if called and observation.turn and control.scope[:4] == previous.control.scope[:4]:
                self.urgent_turn = observation.turn
            changed = not self.same_control_scope(previous.control.scope[:-1], control.scope)
            if now > clicked_at + 6 or called or changed:
                self.pending_action = None
        follow = self.follow_action(control)
        if follow is not None:
            return self.next_button(follow, now)
        if observation.action is not None:
            return self.next_button(observation.action, now)
        if self.pending_action and now <= self.pending_action[1] + 6:
            previous = self.pending_action[0]
            if control and previous.kind not in control.buttons:
                label = "立直牌" if previous.kind == "reach" else f"{ACTION_NAMES[previous.kind]}牌组合"
                self.notice = "等待核对" + label
            return None
        self.pending_action = None
        board = observation.board
        if board is not None and self.left_reaction is not None:
            if self.left_reaction.leads_to(board):
                self.urgent_turn = observation.turn
            self.left_reaction = None
        urgent = (observation.after_call or observation.win_prompt or observation.bank
                  or (self.urgent_turn is not None and self.urgent_turn == observation.turn))
        if board is None and observation.blocked == WAITING_FOR_MODEL:
            self.notice = WAITING_FOR_MODEL
        if self.awaiting:
            plan = self.awaiting
            old = plan.board.turn[-1]
            river = self.observation.river
            if self.observation.round_key == plan.board.round_key and river and len(river) > len(old) and river[:len(old)] == old:
                if self.retry and self.retry[0] == plan.board.turn:
                    self.retry = None
                landed = river[len(old)]
                if landed is not None:
                    self.notice = "已确认打出 " + plan.discard.tile if landed == plan.discard.tile else "牌河已变化"
                    self.awaiting = None
        if self.plan and board and board.turn != self.plan.board.turn:
            self.plan = None
        if self.plan and board and board.turn == self.plan.board.turn and now <= board.expires:
            choice = self.plan.discard
            if board.decision != self.plan.board.decision and not self.plan.retry:
                choice = choose_discard(board.choices, self.rng)
            elif board.choices != self.plan.board.choices:
                choice = self.match_previous(board, choice)
                if choice is None and not self.plan.retry:
                    choice = choose_discard(board.choices, self.rng)
            if choice is not None:
                self.plan = replace(self.plan, board=board, discard=choice)
                self.notice = "等待打出 " + choice.tile
        if board and now <= board.expires and not self.plan:
            allowed, retry = self.available_attempt(board.turn, board.seen)
            choice = None
            if allowed:
                choice = (self.match_previous(board, self.retry[2]) if retry
                          else choose_discard(board.choices, self.rng))
            if choice is not None:
                started = self.turn_started if self.turn == observation.turn and self.turn_started is not None else now
                deadline = now if retry or urgent else started + self.rng.uniform(2, 5)
                self.plan = Plan(board, choice, deadline, started + 5, retry)
                self.notice = ("补打 " if retry else "等待打出 ") + choice.tile
        if self.plan and (urgent or now >= self.plan.deadline - MOTION_LEAD):
            current = self.board_for(self.plan, now)
            move_time = RETRY_MOVE if self.plan.retry else MOVE_TIME
            deadline = max(now + move_time, now if urgent else self.plan.deadline)
            if (current and current.expires >= deadline and current.point(self.plan.discard) is not None
                    and self.available_attempt(current.turn, current.seen)[0]):
                plan = replace(self.plan, deadline=deadline, expires=deadline + .10)
                self.plan = None
                self.attempted.append(plan.board.turn)
                return plan
        return None

    def run(self, create_mouse):
        mouse = None
        while not self.stop.wait(.02):
            if not self.enabled.is_set() and not self.owned_win_switches:
                self.next_plan(self.clock())
                continue
            try:
                if mouse is None:
                    mouse = create_mouse()
                    self._virtual_mouse = bool(getattr(mouse, "virtual_cursor", False))
                if mouse.escape_pressed():
                    self.enabled.clear()
                    continue
                plan = self.next_plan(self.clock())
                if plan is None:
                    continue
                self.pointer_interrupted = False
                self.input_at = None
                self.input_result = None
                started = self.clock()
                try:
                    clicked = self.execute(plan, mouse)
                except OSError:
                    clicked = False
                    self.input_result = "Windows 鼠标接口失败"
                if isinstance(plan, (Plan, ButtonPlan)):
                    self.record_attempt(plan)
                if isinstance(plan, Plan):
                    target = plan.discard.tile
                elif isinstance(plan, ButtonPlan):
                    target = plan.action.label or ACTION_NAMES[plan.action.kind]
                else:
                    target = "和牌开关" if isinstance(plan, SwitchPlan) else "结算确认"
                self.last_input = {"finished_ns": time.time_ns(), "duration_ms": round((self.clock() - started) * 1000),
                                   "retry": plan.retry, "result": self.input_result, "target": target}
                if isinstance(plan, ButtonPlan):
                    if clicked and not plan.action.follows and plan.action.kind in {"chi", "pon", "kan", "reach"}:
                        self.pending_action = (plan.action, self.clock())
                    label = plan.action.label or ACTION_NAMES[plan.action.kind]
                    self.notice = ("已点击 " if clicked else "等待新画面核对 ") + label
                elif isinstance(plan, SwitchPlan):
                    self.record_switch_attempt(plan, clicked)
                elif isinstance(plan, SettlementPlan):
                    self.clicked_settlement = plan.screen
                    self.settlement_retry_at = (None if plan.retry or self.pointer_interrupted
                                                else self.clock() + .80)
                    if clicked:
                        self.notice = "已点击本局结算"
                    else:
                        self.notice = "等待结算画面确认"
                elif clicked:
                    self.awaiting = plan
                    self.notice = "已点击，等待牌河确认"
                else:
                    self.notice = getattr(mouse, "rect_issue", None) or "等待新画面核对弃牌"
            except (OSError, ValueError, RuntimeError):
                self.enabled.clear()
                self.notice = "鼠标操作已暂停"

    def record_attempt(self, plan):
        key = plan.board.turn if isinstance(plan, Plan) else plan.action.key
        selection = plan.discard if isinstance(plan, Plan) else plan.action.tiles
        if self.input_at is None and not self.pointer_interrupted:
            # A frame change or focus loss before SendInput is not a click attempt.
            if self.attempted and self.attempted[-1] == key:
                self.attempted.pop()
            self.deferred = (key, self.clock())
            if isinstance(plan, Plan) and not plan.retry:
                self.plan = plan
            return
        max_retries = 2 if getattr(self, "_virtual_mouse", False) else 1
        retry_count = self._retry_counts.get(key, 0) + (1 if plan.retry else 0)
        if plan.retry:
            self._retry_counts[key] = retry_count
        self.retry = (None if retry_count >= max_retries or self.pointer_interrupted
                      else (key, self.input_at + RETRY_VERIFY, selection))

    def record_switch_attempt(self, plan, clicked):
        input_at = self.input_at if self.input_at is not None else self.clock()
        self.switch_attempt = (plan.key, plan.retry or self.pointer_interrupted, input_at + SWITCH_VERIFY)
        if clicked:
            if plan.desired:
                self.owned_win_switches.add(plan.switch.window)
            self.notice = "已点击左栏「和」，等待画面确认"

    def target_for(self, plan, now, *, final=False):
        if isinstance(plan, SwitchPlan):
            request = self.win_switch_request(self.observation, now)
            if request:
                switch, desired, automatic = request
                if (switch.window == plan.switch.window and switch.frame_size == plan.switch.frame_size
                        and (not automatic or switch.round_name == plan.switch.round_name)
                        and desired == plan.desired and automatic == plan.automatic):
                    return switch.window, switch.frame_size, switch.point
            return None
        if isinstance(plan, ButtonPlan):
            current = self.follow_action(self.observation.controls) if plan.action.follows else self.observation.action
            if (current and current.key == plan.action.key and current.tiles == plan.action.tiles
                    and current.control.expires >= now and current.control.frame_size == plan.action.control.frame_size):
                return current.control.window, current.control.frame_size, current.target
            return None
        if isinstance(plan, SettlementPlan):
            current = self.observation.settlement
            if (plan.screen.same_screen(current) and now <= current.expires
                    and current.frame_size == plan.screen.frame_size
                    and (not final or current.captured > plan.screen.captured)):
                return current.window, current.frame_size, current.point
            return None
        board = self.board_for(plan, now)
        point = board.point(plan.discard) if board else None
        return (board.window, board.frame_size, point) if point is not None else None

    def move_cursor(self, mouse, origin, destination, rect, deadline, ready, *, steps=10):
        start = self.clock()
        previous = origin
        for step, point in enumerate(cursor_path(origin, destination, rect, steps), 1):
            due = start + (deadline - start) * step / steps
            if self.stop.wait(max(0, due - self.clock())) or not ready():
                return False
            if mouse.cursor() != previous:
                self.pointer_interrupted = True
                return False
            if mouse.move(point) is False:
                return False
            previous = point
        return mouse.cursor() == destination

    def execute(self, plan, mouse):
        self.input_result = "目标画面已变化"
        target = self.target_for(plan, self.clock())
        if target is None:
            return False
        window, frame_size, point = target
        rect = mouse.client_rect(window, frame_size)
        if rect is None:
            self.input_result = getattr(mouse, "rect_issue", None) or "窗口未激活或尺寸已变化"
            return False
        left, top, width, height = rect
        destination = left + round(point[0] * width), top + round(point[1] * height)
        origin = mouse.cursor()
        hand_top = (min(box[1] for box in plan.board.boxes) if isinstance(plan, Plan)
                    else plan.action.park_top if isinstance(plan, ButtonPlan) else None)
        tolerance = 5 if isinstance(plan, Plan) or (isinstance(plan, ButtonPlan) and plan.action.park_top is not None) else 12

        def available_at(target):
            if mouse.escape_pressed():
                self.enabled.clear()
                return False
            automatic = not isinstance(plan, SwitchPlan) or plan.automatic
            return (self.enabled.is_set() == automatic and not self.stop.is_set()
                    and mouse.client_rect(window, frame_size) == rect and mouse.can_click(window, target))

        def ready(*, final=False):
            now = self.clock()
            latest = self.target_for(plan, now, final=final)
            stable = latest is not None and all(abs(a - b) * size <= tolerance
                                                for a, b, size in zip(latest[2], point, frame_size))
            return now <= plan.expires and stable and available_at(destination)

        def park():
            if hand_top is None or self.pointer_interrupted:
                return
            current = mouse.cursor()
            if current == origin and current != destination:
                return
            if current != destination and current[1] < top + hand_top - 20:
                return
            # Clear a tile we raised, including when a newer frame cancelled mid-move.
            parked = (current[0], top + max(0, math.floor(hand_top - .10 * height)))
            if getattr(mouse, "virtual_cursor", False):
                mouse.move(parked)
                return
            self.move_cursor(mouse, current, parked, rect, self.clock() + .17,
                             lambda: available_at(parked), steps=8)

        move_steps = 3 if getattr(mouse, "virtual_cursor", False) else 10
        if not self.move_cursor(mouse, origin, destination, rect, plan.deadline, ready, steps=move_steps):
            self.input_result = ("鼠标被手动移动" if self.pointer_interrupted
                                 else getattr(mouse, "rect_issue", None) or "移动时未通过目标核对")
            if origin != destination:
                park()
            return False
        until_deadline = plan.deadline - self.clock()
        if (until_deadline > 0 and self.stop.wait(until_deadline)) or not ready(final=True):
            self.input_result = getattr(mouse, "rect_issue", None) or "点击前未通过目标核对"
            if origin != destination:
                park()
            return False
        if mouse.cursor() != destination:
            self.pointer_interrupted = True
            self.input_result = "鼠标被手动移动"
            return False
        clicked = mouse.click()
        self.input_at = self.clock()
        self.input_result = "鼠标已发送，等待游戏确认" if clicked else "Windows 未确认鼠标输入"
        if hand_top is not None and not self.stop.wait(.045):
            park()
        return clicked
