"""Keep model advice attached to the last confirmed decision."""

from round_tracker import RoundTracker

REACTIONS = {"chi", "pon", "daiminkan", "hora"}


def format_options(candidates, phase, tile_names):
    if phase == "reaction":
        candidates = [choice for choice in candidates
                      if choice["mjai"]["type"] in REACTIONS | {"none"}]
        if not any(choice["mjai"]["type"] in REACTIONS for choice in candidates):
            return []

    options = []
    for choice in candidates[:3]:
        action = choice["mjai"]
        kind = action["type"]
        label = choice["label"]
        if kind == "chi":
            tiles = sorted([action["pai"], *action["consumed"]])
            label = "吃 " + "、".join(tile_names.get(tile, tile) for tile in tiles)
        elif kind in {"pon", "daiminkan"}:
            label = ("碰 " if kind == "pon" else "杠 ") + tile_names.get(action["pai"], action["pai"])
        elif kind == "hora" and phase == "reaction":
            label = "荣和"
        options.append({"label": label, "prob": choice["prob"]})
    return options


class AdviceSession:
    def __init__(self, evaluate, tile_names):
        self.evaluate = evaluate
        self.tile_names = tile_names
        self.tracker = RoundTracker()
        self.options = []
        self.last_decision = None
        self.outside_frames = 0

    def clear(self):
        self.options = []
        self.last_decision = None

    def discarded_since_last_decision(self, reading):
        key, actor, phase, _, _, rivers, _ = self.last_decision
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
        if reading.get("status") == "waiting":
            self.outside_frames += 1
            if self.outside_frames >= 3:
                self.clear()
                self.tracker = RoundTracker()
            status = "保留本次建议 · 等待牌面" if self.options else reading["message"]
            return status, self.options

        self.outside_frames = 0
        status = self.tracker.observe(reading)
        position = self.tracker.decision_position
        if self.last_decision and (
            self.tracker.key != self.last_decision[0]
            or (self.tracker.synchronized and position != self.last_decision)
            or self.discarded_since_last_decision(reading)
        ):
            self.clear()
        if status is not None:
            if self.options:
                return ("保留本次建议" if self.tracker.synchronized else "保留本次建议 · 等待牌面"), self.options
            return status, []

        phase = self.tracker.position.phase
        if self.last_decision != position:
            candidates = self.evaluate(self.tracker.history)
            options = format_options(candidates, phase, self.tile_names)
            if not options:
                return "等待可评估的合法动作", []
            self.options, self.last_decision = options, position
        return ("副露选择" if phase == "reaction" else "你的出牌回合"), self.options
