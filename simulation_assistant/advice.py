"""Keep model advice attached to the last confirmed decision."""

from auto_discard import Discard
from round_tracker import (RoundTracker, SEATS, confirmed_screen_riichi, discard_context_matches, post_call_turn,
                           riichi_payments, stick_count_confirmed)
from reaction_context import partial_reaction_history
from snapshot_advice import screen_hand

REACTIONS = {"chi", "pon", "daiminkan", "hora"}


def discard_scores(candidates):
    return tuple(Discard(choice["mjai"]["pai"], choice["prob"], choice["mjai"].get("tsumogiri", False))
                 for choice in candidates if choice["mjai"]["type"] == "dahai")


def format_options(candidates, phase, tile_names):
    if phase == "reaction":
        candidates = [choice for choice in candidates
                      if choice["mjai"]["type"] in REACTIONS | {"none"}]
        if not any(choice["mjai"]["type"] in REACTIONS for choice in candidates):
            return []

    options = []
    discards = 0
    for choice in candidates:
        action = choice["mjai"]
        kind = action["type"]
        if kind == "dahai":
            if discards >= 3:
                continue
            discards += 1
        label = choice["label"]
        if kind == "chi":
            tiles = sorted([action["pai"], *action["consumed"]])
            label = "吃 " + "、".join(tile_names.get(tile, tile) for tile in tiles)
        elif kind in {"pon", "daiminkan"}:
            label = ("碰 " if kind == "pon" else "杠 ") + tile_names.get(action["pai"], action["pai"])
        elif kind in {"reach", "none"}:
            label = "立直" if kind == "reach" else "跳过"
        elif kind in {"ankan", "kakan"}:
            tile = action.get("pai") or action["consumed"][0]
            label = ("暗杠 " if kind == "ankan" else "加杠 ") + tile_names.get(tile, tile)
        elif kind == "hora":
            label = "荣和" if phase == "reaction" else "自摸"
        options.append({"label": label, "prob": choice["prob"]})
    return options


def reaction_discard(reading, previous, verified):
    if verified and verified.actor != 0 and verified.phase == "reaction":
        return SEATS[verified.actor], verified.rivers[verified.actor][-1][0]
    rivers = reading.get("rivers", {})
    last_tiles = {seat: river[-1]["pai"] for seat, river in rivers.items() if seat != "self" and river}
    if previous:
        advanced = [seat for seat in last_tiles if len(rivers[seat]) > len(previous.rivers[SEATS.index(seat)])]
        if len(advanced) == 1:
            return advanced[0], last_tiles[advanced[0]]
        if not advanced and previous.actor != 0 and previous.phase == "reaction":
            seat = SEATS[previous.actor]
            if last_tiles.get(seat) == previous.rivers[previous.actor][-1][0]:
                return seat, last_tiles[seat]
    active = reading.get("active_seat")
    if active in last_tiles:
        return active, last_tiles[active]
    dealer = reading.get("dealer")
    if dealer in SEATS and len(rivers) == len(SEATS) and not any(reading.get("melds", {}).values()):
        count = sum(map(len, rivers.values()))
        rotation = SEATS.index(dealer)
        expected = [sum((rotation + turn) % 4 == actor for turn in range(count)) for actor in range(4)]
        seat = SEATS[(rotation + count - 1) % 4]
        if seat in last_tiles and expected == [len(rivers[s]) for s in SEATS]:
            return seat, last_tiles[seat]
    return None


def new_reaction_discard(reading, previous):
    if (previous is None or reading.get("drawn_slot") or reading.get("drawn") or post_call_turn(reading)
            or reading.get("status") not in {"visible", "inconclusive"}):
        return None
    added = []
    for actor, seat in enumerate(SEATS):
        river = reading.get("rivers", {}).get(seat, ())
        prior = previous.rivers[actor]
        if len(river) not in (len(prior), len(prior) + 1):
            return None
        if any(entry.get("pai") != tile for entry, (tile, _) in zip(river, prior)):
            return None
        if len(river) > len(prior):
            added.append((seat, river[-1].get("pai")))
    if len(added) == 1 and added[0][0] in SEATS[1:] and reading.get("active_seat") in (None, added[0][0]):
        return added[0] if added[0][1] else None
    return None


def prior_reaction_hand(reading, previous):
    if previous is None or len(previous.hand) % 3 != 1:
        return None
    own_river = reading.get("rivers", {}).get("self")
    own_melds = reading.get("melds", {}).get("self")
    if own_river is None or own_melds is None or len(own_melds) != len(previous.melds[0]):
        return None
    if tuple(entry.get("pai") for entry in own_river) != tuple(tile for tile, _ in previous.rivers[0]):
        return None
    if any(group["type"] != old.kind or tuple(group["tiles"]) != old.tiles
           for group, old in zip(own_melds, previous.melds[0])):
        return None
    return list(previous.hand)


class AdviceSession:
    def __init__(self, evaluate, tile_names, evaluate_snapshot=None, *, estimate_reactions=False, reach_legal=None):
        self.evaluate = evaluate
        self.tile_names = tile_names
        self.evaluate_snapshot = evaluate_snapshot
        self.estimate_reactions = estimate_reactions
        self.reach_legal = reach_legal
        self.tracker = RoundTracker()
        self.options = []
        self.last_decision = None
        self.discard_candidates = ()
        self.action_choice = self.action_phase = self.action_target = self.win_choice = None
        self.reach_candidates = ()
        self.snapshot_active = False
        self.snapshot_reacting = False
        self.snapshot_position = None
        self.estimated_reaction = False
        self.last_reaction_probe = None
        self.riichi_round = None
        self.riichi_seats = set()
        self.source_hwnd = 0

    def clear(self):
        self.options = []
        self.last_decision = None
        self.discard_candidates = ()
        self.action_choice = self.action_phase = self.action_target = self.win_choice = None
        self.reach_candidates = ()
        self.snapshot_active = False
        self.snapshot_reacting = False
        self.snapshot_position = None
        self.estimated_reaction = False
        self.last_reaction_probe = None

    @property
    def opponent_riichi(self):
        return [seat for seat in SEATS[1:] if seat in self.riichi_seats]

    def use_snapshot(self, reading, *, actual_prompt=True):
        if self.evaluate_snapshot is None:
            return False
        options = self.evaluate_snapshot(reading)
        reacting = bool(reading.get("reaction_prompt"))
        if not options or (reacting and not actual_prompt and len(options) < 2):
            return False
        self.estimated_reaction = False
        self.action_choice = self.action_phase = self.action_target = self.win_choice = None
        self.reach_candidates = ()
        if reacting and len(options) > 1 and self.estimate_reactions:
            history = partial_reaction_history(reading)
            if history:
                candidates = [item for item in self.evaluate(history)
                              if item["mjai"]["type"] in REACTIONS | {"none"}]
                scored = format_options(candidates, "reaction", self.tile_names)
                by_label = {item["label"].replace("赤", ""): item["prob"] for item in scored}
                for item in options:
                    prob = by_label.get(item["label"].replace("赤", ""))
                    if prob is not None:
                        item.pop("detail", None)
                        item["prob"] = prob
                if any("prob" in item and item["label"] != "跳过" for item in options):
                    total = sum(item.get("prob", 0) for item in options)
                    if total > 0:
                        for item in options:
                            if "prob" in item:
                                item["prob"] = 100 * item["prob"] / total
                        self.estimated_reaction = True
                        options.sort(key=lambda item: -item.get("prob", -1))
                        if scored and options[0]["label"].replace("赤", "") == scored[0]["label"].replace("赤", ""):
                            self.set_action(candidates, "reaction", reading.get("reaction_discard"))
                if not self.estimated_reaction:
                    for item in options:
                        item.pop("prob", None)
                        item["detail"] = "可选"
        self.last_decision = None
        self.discard_candidates = ()
        for option in options:
            option.pop("_tile", None)
        self.options = options
        self.snapshot_active = True
        self.snapshot_reacting = bool(reading.get("reaction_prompt"))
        self.snapshot_position = self.tracker.decision_position
        return True

    def set_action(self, candidates, phase, target=None):
        self.action_phase = phase
        self.action_choice = candidates[0]["mjai"] if candidates else None
        self.win_choice = next((choice["mjai"] for choice in candidates if choice["mjai"]["type"] == "hora"), None)
        self.action_target = target
        self.reach_candidates = ()

    def discarded_since_last_decision(self, reading):
        key, actor, phase, _, _, rivers, _ = self.last_decision[:7]
        if (actor, phase) != (0, "discard"):
            return False
        round_name, honba, _ = key
        if reading.get("round") != round_name or reading.get("honba") != honba:
            return False
        prior = rivers[0]
        current = reading.get("rivers", {}).get("self", ())
        if len(current) <= len(prior):
            return False
        prefix = tuple((item["pai"], item["riichi"]) for item in current[:len(prior)])
        return prefix == prior and current[len(prior)]["pai"] is not None

    def update(self, reading):
        hwnd = reading.get("source_hwnd", 0)
        if hwnd and hwnd != self.source_hwnd:
            self.clear()
            self.tracker = RoundTracker()
            self.riichi_round = None
            self.riichi_seats.clear()
            self.source_hwnd = hwnd

        if reading.get("status") == "waiting":
            self.tracker.observe(reading)
            status = "保留本次建议 · 等待牌面" if self.options else reading["message"]
            return status, self.options

        previous = self.tracker.position
        previous_key = self.tracker.key
        actual_prompt = bool(reading.get("reaction_prompt"))
        status = self.tracker.observe(reading)
        reading = self.tracker.current_frame(reading)
        position = self.tracker.decision_position
        round_key = reading.get("round"), reading.get("honba")
        if self.tracker.synchronized:
            round_key = self.tracker.key[:2]
            self.riichi_seats = {SEATS[actor] for actor in self.tracker.position.reaches}
            self.riichi_round = round_key
        elif None not in round_key and round_key != self.riichi_round:
            self.riichi_round = round_key
            self.riichi_seats.clear()
        sticks = reading.get("riichi_sticks")
        if previous and previous_key[:2] == round_key and stick_count_confirmed(reading):
            scores = reading.get("scores", {})
            self.riichi_seats.update(SEATS[actor] for actor in
                                     riichi_payments(previous.scores, [scores.get(seat) for seat in SEATS], previous.sticks, sticks))
        self.riichi_seats.update(confirmed_screen_riichi(reading))
        verified = self.tracker.position if self.tracker.synchronized else None
        if actual_prompt:
            target = reaction_discard(reading, previous, verified)
        elif not verified and previous_key and previous_key[:2] == round_key:
            target = new_reaction_discard(reading, previous)
        else:
            target = None
        reading = {**reading, "riichi": dict.fromkeys(self.riichi_seats, True),
                   "reaction_prompt": actual_prompt or target is not None, "reaction_discard": target}
        if not reading.get("dora_indicators") and previous_key and previous_key[:2] == round_key:
            reading["dora_indicators"] = list(previous.dora)
        if target and previous_key and previous_key[:2] == round_key and screen_hand(reading) is None:
            known_hand = prior_reaction_hand(reading, previous)
            if known_hand:
                reading.update(hand=known_hand, drawn_slot=False, drawn=None)
        snapshot_status = "副露选择" if reading.get("reaction_prompt") else "你的出牌回合"
        hand = screen_hand(reading)
        turn_ended = hand is not None and len(hand) % 3 == 1 and not reading.get("reaction_prompt")
        if self.last_decision and (
            self.tracker.key != self.last_decision[0]
            or (self.tracker.synchronized and position != self.last_decision)
            or self.discarded_since_last_decision(reading)
        ):
            self.clear()
        if actual_prompt and target and self.last_decision == position and self.action_phase == "reaction":
            # A score can be ready before the client's reaction buttons appear.
            self.action_target = target
        if status is not None:
            if not self.tracker.synchronized and self.options and discard_context_matches(reading, self.last_decision):
                return "保留本次建议 · 等待牌面", self.options
            if (not self.tracker.synchronized and self.last_decision and self.options
                    and self.action_phase == "reaction" and reading.get("call_groups")
                    and self.last_decision[0][:2] == round_key):
                # The meld choice panel covers river tiles; preserve the confirmed Mortal reaction choice.
                return "副露选择", self.options
            if verified and verified.phase == "reaction" and verified.actor != 0:
                if self.last_decision == position and self.options:
                    return "副露选择", self.options
                if self.last_reaction_probe != position:
                    self.last_reaction_probe = position
                    candidates = [item for item in self.evaluate(self.tracker.history)
                                  if item["mjai"]["type"] in REACTIONS | {"none"}]
                    options = format_options(candidates, "reaction", self.tile_names)
                    if options:
                        self.options, self.last_decision = options, position
                        self.set_action(candidates, "reaction", target)
                        self.snapshot_active = self.estimated_reaction = False
                        return "副露选择", options
            tracked_action_advanced = self.tracker.synchronized and position != self.snapshot_position
            if self.snapshot_active and (tracked_action_advanced or (turn_ended and not self.snapshot_reacting)):
                self.clear()
            current_hand_matches = self.last_decision is not None and hand and tuple(sorted(hand)) == self.last_decision[4]
            can_fallback = reading.get("reaction_prompt") or (not self.tracker.synchronized and not current_hand_matches)
            if can_fallback and self.use_snapshot(reading, actual_prompt=actual_prompt):
                return snapshot_status, self.options
            if self.options:
                return ("保留本次建议" if self.tracker.synchronized else "保留本次建议 · 等待牌面"), self.options
            return status, []

        phase = self.tracker.position.phase
        if self.last_decision != position:
            candidates = self.evaluate(self.tracker.history)
            if phase == "reaction":
                candidates = [item for item in candidates if item["mjai"]["type"] in REACTIONS | {"none"}]
            options = format_options(candidates, phase, self.tile_names)
            if not options:
                if self.use_snapshot(reading, actual_prompt=actual_prompt):
                    return snapshot_status, self.options
                return "等待可评估的合法动作", []
            self.options, self.last_decision = options, position
            self.snapshot_active = self.estimated_reaction = False
            self.set_action(candidates, phase, target)
            self.discard_candidates = ()
            if phase == "discard":
                best = self.action_choice["type"]
                if best == "dahai":
                    self.discard_candidates = discard_scores(candidates)
                elif best == "reach" and self.reach_legal is not None:
                    self.reach_candidates = self.reach_legal(reading, discard_scores(candidates))
        return ("副露选择" if phase == "reaction" else "你的出牌回合"), self.options
