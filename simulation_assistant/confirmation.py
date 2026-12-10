"""Ask about a specific missing observation and keep answers scoped to its round."""

from copy import deepcopy
import re

from round_tracker import (RoundTracker, SEATS, confirmed_screen_riichi, empty_opening_table, refresh_checks,
                           stick_count_confirmed)

SEAT_NAMES = dict(zip(SEATS, ("自己", "下家", "对家", "上家")))
MELD_NAMES = {"吃": "chi", "碰": "pon", "杠": "daiminkan", "明杠": "daiminkan", "暗杠": "ankan", "加杠": "kakan"}


def hand_anchor(reading):
    rivers = reading.get("rivers", {})
    melds = reading.get("melds", {})
    return tuple(len(rivers.get(seat, ())) for seat in SEATS), tuple(len(melds.get(seat, ())) for seat in SEATS)


class Confirmations:
    def __init__(self, tile_names):
        self.tile_names = tile_names
        self.codes = {**{tile.lower(): tile for tile in tile_names}, **{name: tile for tile, name in tile_names.items()}}
        self.source = 0
        self.scope = None
        self.frame = None
        self.pending = None
        self.seen = None
        self.sequence = 0
        self.skipped = set()
        self.corrections = {}
        self.payment = None
        self.history = []

    @property
    def prompt(self):
        if self.pending is None:
            return None
        return {key: value for key, value in self.pending.items() if key not in {"target", "anchors"}}

    def reset(self, scope):
        self.scope = scope
        self.frame = self.pending = self.seen = self.payment = None
        self.skipped.clear()
        self.corrections.clear()
        self.history.clear()

    def bind(self, reading):
        source = reading.get("source_hwnd")
        if source and source != self.source:
            self.source = source
            self.reset(None)
        if reading.get("status") == "settlement":
            self.pending = self.seen = None
            return
        if reading.get("status") not in {"visible", "inconclusive"}:
            return
        scope = (reading.get("round"), reading.get("honba"), reading.get("dealer"))
        if None in scope:
            return
        new_deal = (empty_opening_table(reading) and self.frame
                    and sum(map(len, self.frame.get("rivers", {}).values())) > 8)
        if scope != self.scope or new_deal:
            self.reset(scope)
        self.frame = reading
        state = {key: value for key, value in reading.items() if key not in {"captured_ns", "vision_ms"}}
        if not self.history or self.history[-1] != state:
            self.history.append(state)

    def observe(self, reading, tracker, riichi_seats):
        if self.frame is not reading:
            return
        corrected = self.apply(reading)
        prepared = tracker.current_frame(corrected)
        # The visible pot can still be asking for an attribution even while
        # the tracker is holding the previous balanced points ledger.
        corrected = {**prepared, **{key: corrected[key] for key in ("riichi_sticks", "riichi_sticks_ocr")
                                    if key in corrected}}
        if self.pending and self.resolved(self.pending["target"], corrected, tracker):
            self.pending = self.seen = None
        issue = self.find_issue(corrected, tracker, set(riichi_seats))
        if self.pending:
            return
        target = issue and issue["target"]
        if issue and (target == self.seen or (reading.get("reaction_prompt") and target[0] == "river")):
            self.sequence += 1
            self.pending = {**issue, "id": self.sequence}
        self.seen = target

    @staticmethod
    def resolved(target, reading, tracker):
        kind = target[0]
        if kind == "meld":
            return len(reading.get("melds", {}).get(target[1], ())) > target[2]
        if not tracker.synchronized:
            return False
        if kind == "river":
            _, seat, index, prefix = target
            river = reading.get("rivers", {}).get(seat, ())
            known = tracker.position.rivers[SEATS.index(seat)]
            prefix_ok = all(tile in (None, entry.get("pai")) for tile, entry in zip(prefix, river))
            if index < len(river) and index < len(known) and river[index].get("pai") == known[index][0]:
                return prefix_ok
            # If the questioned discard was called away (chi/pon/kan) and the tracker is synchronized,
            # that slot no longer exists in the reconciled river.
            return index >= len(known) and len(river) == len(known) and prefix_ok
        if kind == "drawn":
            return hand_anchor(reading) == target[1] and bool(reading.get("drawn"))
        if kind == "hand":
            hand = reading.get("hand") or ()
            return hand_anchor(reading) == target[1] and target[2] < len(hand) and hand[target[2]] is not None
        return False

    def find_issue(self, reading, tracker, known_riichi):
        hand = reading.get("hand")
        rivers = reading.get("rivers", {})
        if reading.get("drawn_slot") and reading.get("drawn") is None and hand:
            issue = self.question(("drawn", hand_anchor(reading), tuple(hand)), "刚摸到的是什么牌？", "输入牌")
            if issue:
                return issue
        if hand:
            for index, tile in enumerate(hand):
                if tile is None:
                    issue = self.question(("hand", hand_anchor(reading), index, tuple(hand)),
                                          f"手牌从左数第 {index + 1} 张是什么？", "输入牌")
                    if issue:
                        return issue
        for index, tile in enumerate(reading.get("dora_indicators", ())):
            if tile is None:
                issue = self.question(("dora", index), f"第 {index + 1} 张宝牌指示牌是什么？", "输入牌")
                if issue:
                    return issue

        if not reading.get("call_groups") and "river_wall_mismatch" not in reading.get("checks", ()):
            for seat, river in rivers.items():
                for index, entry in enumerate(river):
                    prior = tracker.position.rivers[SEATS.index(seat)] if tracker.position else ()
                    old = prior[index][0] if index < len(prior) and tracker.key and tracker.key[:2] == self.scope[:2] else None
                    tile = entry["pai"]
                    uncertain = tile is None or (reading["status"] == "visible" and not tracker.synchronized and old and old != tile)
                    if uncertain:
                        anchors = tuple(entry["pai"] for entry in river[:index])
                        choices = [(self.tile_names.get(value, value), value) for value in dict.fromkeys((old, tile)) if value]
                        issue = self.question(("river", seat, index, anchors), f"{SEAT_NAMES[seat]}第 {index + 1} 张弃牌是什么？",
                                              "输入牌", choices)
                        if issue:
                            return issue

        for seat, count in reading.get("meld_counts", {}).items():
            groups = reading.get("melds", {}).get(seat, ())
            if count is not None and len(groups) < count:
                issue = self.question(("meld", seat, len(groups)), f"{SEAT_NAMES[seat]}漏读了一组副露，是什么？", "输入副露")
                if issue:
                    return issue

        sticks = reading.get("riichi_sticks")
        if sticks is None or not stick_count_confirmed(reading):
            return None
        known_riichi.update(confirmed_screen_riichi(reading))
        if self.payment is None or sticks < self.payment[0]:
            self.payment = (sticks, known_riichi)
        elif sticks > self.payment[0]:
            before, declared = self.payment
            if len(known_riichi - declared) >= sticks - before:
                self.payment = (sticks, known_riichi)
            else:
                candidates = [seat for seat in SEATS if seat not in known_riichi and rivers.get(seat)]
                anchors = {seat: (len(rivers[seat]) - 1, tuple(tile["pai"] for tile in rivers[seat][:-1])) for seat in candidates}
                if candidates:
                    return self.question(("riichi_question", sticks, tuple(seat for seat in SEATS if seat in known_riichi)),
                                         "看到新增立直棒，哪家立直了？", None,
                                         [(SEAT_NAMES[seat], seat) for seat in candidates], anchors)
        return None

    def question(self, target, text, entry, choices=(), anchors=None):
        if target in self.skipped or target in self.corrections:
            return None
        return {"target": target, "text": text, "entry": entry, "choices": list(choices), "anchors": anchors}

    def answer(self, identifier, answer):
        """Return whether the answer changed a reading and an optional validation message."""
        if self.pending is None or self.pending["id"] != identifier:
            return False, None
        question = self.pending
        target = question["target"]
        kind = target[0]
        if answer is None:
            self.skipped.add(target)
            self.pending = self.seen = None
            return False, None
        if kind == "riichi_question":
            if answer not in question["anchors"]:
                return False, "请选择立直的座位"
            index, prefix = question["anchors"][answer]
            self.corrections[("riichi", answer, index, prefix)] = True
        elif kind == "meld":
            try:
                self.corrections[target] = self.parse_meld(answer, target[1])
            except ValueError as error:
                return False, str(error)
        else:
            tile = self.codes.get(answer.strip().lower())
            if tile is None:
                return False, "请输入牌名，例如 三索 或 3s"
            self.corrections[target] = tile
        self.pending = self.seen = None
        return True, None

    def replay(self, advice):
        tracker = RoundTracker()
        for reading in self.history[:-1]:
            tracker.observe(self.apply(reading))
        advice.tracker = tracker
        advice.clear()
        advice.riichi_round = None
        advice.riichi_seats.clear()
        return advice.update(self.apply(self.frame))

    def parse_meld(self, answer, actor):
        parts = re.split(r"[\s,，、]+", answer.strip())
        kind = MELD_NAMES.get(parts[0])
        if kind is None or len(parts) < 2:
            raise ValueError("例如 碰 白 上家 或 暗杠 5p")
        source = next((seat for seat, name in SEAT_NAMES.items() if name == parts[-1]), None)
        tiles = [self.codes.get(part.lower()) for part in (parts[1:-1] if source else parts[1:])]
        if not tiles or None in tiles or (kind != "ankan" and (source is None or actor == source)):
            raise ValueError("请填写牌名和放牌的座位。暗杠只需牌名")
        size = 4 if kind in {"ankan", "daiminkan", "kakan"} else 3
        if len(tiles) == 1 and kind != "chi":
            base = tiles[0].removesuffix("r")
            tiles += [base] * (size - 1)
            if size == 4 and base in {"5m", "5p", "5s"} and not tiles[0].endswith("r"):
                tiles[-1] += "r"
        bases = [tile.removesuffix("r") for tile in tiles]
        if len(tiles) != size or sum(tile.endswith("r") for tile in tiles) > 1:
            raise ValueError("请核对副露的牌数和红五")
        if kind == "chi":
            if (SEATS.index(actor) != (SEATS.index(source) + 1) % 4 or not all(len(tile) == 2 for tile in bases)
                    or len({tile[1] for tile in bases}) != 1 or len(set(bases)) != 3
                    or int(max(bases)[0]) - int(min(bases)[0]) != 2):
                raise ValueError("吃要来自上家，并填写三张连续的同花色牌，被吃的牌放第一张")
        elif len(set(bases)) != 1:
            raise ValueError("碰和杠需要相同的牌")
        group = {"type": kind, "tiles": tiles}
        if kind != "ankan":
            group.update({"from": source, "called_idx": 0, "called": tiles[0]})
        if kind == "kakan":
            group["added_idx"] = 3
        return group

    def apply(self, reading):
        scope = (reading.get("round"), reading.get("honba"), reading.get("dealer"))
        if not self.corrections or scope != self.scope or reading.get("source_hwnd", 0) not in (0, self.source):
            return reading
        updated = deepcopy(reading)
        changed = False
        for field, value in self.corrections.items():
            kind = field[0]
            if kind == "drawn":
                if (hand_anchor(updated) == field[1] and tuple(updated.get("hand") or ()) == field[2]
                        and updated.get("drawn_slot")):
                    updated["drawn"] = value
                    changed = True
            elif kind == "hand":
                _, anchor, index, tiles = field
                hand = updated.get("hand") or ()
                if (hand_anchor(updated) == anchor and len(hand) == len(tiles)
                        and all(tile is None or tile == known for tile, known in zip(tiles, hand))):
                    hand[index] = value
                    changed = True
            elif kind == "dora":
                indicators = updated.get("dora_indicators", ())
                if field[1] < len(indicators):
                    indicators[field[1]] = value
                    changed = True
            elif kind == "meld":
                _, seat, index = field
                groups = updated.get("melds", {}).get(seat)
                if groups is not None and len(groups) == index:
                    groups.append(value)
                    changed = True
            else:
                _, seat, index, prefix = field
                river = updated.get("rivers", {}).get(seat, ())
                if index >= len(river) or any(tile and tile != entry["pai"] for tile, entry in zip(prefix, river)):
                    continue
                if kind == "river":
                    river[index]["pai"] = value
                else:
                    river[index]["riichi"] = True
                    updated.setdefault("riichi", {})[seat] = True
                    if seat not in updated.setdefault("manual_riichi", []):
                        updated["manual_riichi"].append(seat)
                changed = True
        if not changed:
            return reading
        if updated.get("status") == "inconclusive":
            refresh_checks(updated)
        return updated
