"""Translate successive public Mahjong Soul screenshots to a consistent MJAI history."""

from collections import Counter, deque
from dataclasses import dataclass, replace

SEATS = ("self", "right", "across", "left")
WINDS = {"东": "E", "南": "S", "西": "W", "北": "N", "東": "E"}


def post_call_turn(reading):
    hand = reading.get("hand")
    melds = reading.get("melds", {}).get("self", ())
    meld = melds[-1] if melds else {}
    tiles = meld.get("tiles", ())
    return (bool(hand and melds) and not reading.get("drawn_slot") and not reading.get("drawn")
            and reading.get("active_seat") in (None, "self")
            and len(hand) == 14 - 3 * len(melds) and None not in hand
            and meld.get("type") in {"chi", "pon"} and len(tiles) == 3 and None not in tiles
            and meld.get("called") in tiles)


def post_call_forbidden(meld):
    called = meld["called"].removesuffix("r")
    forbidden = {called}
    if meld["type"] == "chi":
        low, _, high = sorted(int(tile[0]) for tile in meld["tiles"])
        rank = int(called[0])
        if rank == low and high < 9:
            forbidden.add(f"{high + 1}{called[1]}")
        if rank == high and low > 1:
            forbidden.add(f"{low - 1}{called[1]}")
    return forbidden


def open_meld_seats(reading):
    """Seats whose menzen is broken by chi, pon, daiminkan, or kakan (ankan preserves menzen)."""
    melds = reading.get("melds", {})
    return {seat for seat, groups in melds.items()
            if any(group.get("type") != "ankan" for group in groups)}


def self_sideways_plausible(reading):
    """On a closed hand with zero confirmed sticks, only the latest discard can still have its stick in flight."""
    if "self" in open_meld_seats(reading):
        return False
    own_river = reading.get("rivers", {}).get("self", ())
    sideways = [index for index, entry in enumerate(own_river) if entry.get("riichi")]
    if not sideways:
        return False
    sticks = reading.get("riichi_sticks")
    if sticks == 0 and stick_count_confirmed(reading):
        return sideways == [len(own_river) - 1]
    return True


def confirmed_screen_riichi(reading):
    open_seats = open_meld_seats(reading)
    physical = set(reading.get("riichi_stick_seats", ())) if (reading.get("riichi_sticks") or 0) > 0 else set()
    sideways = {seat for seat, marked in reading.get("riichi", {}).items() if marked} - open_seats
    own = {"self"} if ("self" in sideways and self_sideways_plausible(reading)) else set()
    return ((physical & sideways) | set(reading.get("manual_riichi", ())) | own) - open_seats


def riichi_payments(before, after, sticks_before, sticks_after):
    if sticks_after is None or sticks_after <= sticks_before or any(score is None for score in after):
        return set()
    differences = [a - b for a, b in zip(before, after)]
    if any(change not in (0, 1000) for change in differences) or sum(differences) != 1000 * (sticks_after - sticks_before):
        return set()
    return {actor for actor, change in enumerate(differences) if change == 1000}


def stick_count_confirmed(reading):
    return reading.get("riichi_sticks_ocr", reading.get("riichi_sticks")) == reading.get("riichi_sticks")


@dataclass(frozen=True)
class Meld:
    kind: str
    tiles: tuple
    source: int | None
    called: int | None
    added: int | None

    @classmethod
    def from_visible(cls, group):
        source = group.get("from")
        tiles = tuple(group["tiles"])
        called, added = group.get("called_idx"), group.get("added_idx")
        if any(index is not None and (not isinstance(index, int) or not 0 <= index < len(tiles))
               for index in (called, added)):
            raise ValueError("等待完整副露位置")
        return cls(group["type"], tiles, SEATS.index(source) if source else None, called, added)

    def visible(self):
        group = {"type": self.kind, "tiles": list(self.tiles)}
        if self.called is not None and self.source is not None:
            group.update(called=self.called_tile, called_idx=self.called, **{"from": SEATS[self.source]})
        if self.added is not None:
            group["added_idx"] = self.added
        return group

    def matches(self, other):
        return (self.kind == other.kind and self.source == other.source and self.called_tile == other.called_tile
                and Counter(self.tiles) == Counter(other.tiles)
                and (self.tiles[self.added] if self.added is not None else None)
                == (other.tiles[other.added] if other.added is not None else None))

    @property
    def called_tile(self):
        return None if self.called is None else self.tiles[self.called]

    @property
    def consumed(self):
        return tuple(tile for index, tile in enumerate(self.tiles) if index != self.called)

    def before_addition(self):
        return Meld("pon", self.tiles[:self.added] + self.tiles[self.added+1:],
                    self.source, self.called, None)


@dataclass(frozen=True)
class View:
    key: tuple
    remaining: int | None
    hand: tuple
    standing: tuple
    drawn: str | None
    active: int | None
    rivers: tuple
    melds: tuple
    scores: tuple
    sticks: int
    dora: tuple
    reacting: bool
    sticks_confirmed: bool

    @classmethod
    def from_reading(cls, row):
        if row.get("status") != "visible":
            raise ValueError("等待清晰牌面")
        if (row.get("round") is None or row.get("dealer") is None
                or row.get("honba") is None or row.get("riichi_sticks") is None):
            raise ValueError("等待局数和计分板")
        standing = tuple(row["hand"])
        drawn = row.get("drawn")
        dora = tuple(row["dora_indicators"])
        melds = tuple(tuple(Meld.from_visible(m) for m in row["melds"][seat]) for seat in SEATS)
        open_seats = open_meld_seats(row)
        own_ok = {"self"} if self_sideways_plausible(row) else set()
        confirmed = (confirmed_screen_riichi(row) | own_ok) - open_seats
        rivers = tuple(tuple((entry["pai"], entry["riichi"] and seat in confirmed) for entry in row["rivers"][seat])
                       for seat in SEATS)
        if (None in standing or not dora or None in dora or any(None in m.tiles for group in melds for m in group)
                or (row.get("drawn_slot") and drawn is None)):
            raise ValueError("等待完整牌面")
        if any(m.kind == "kakan" and m.added is None for group in melds for m in group):
            raise ValueError("等待加杠牌面")
        key = (row["round"], row["honba"], SEATS.index(row["dealer"]))
        if key[0][0] not in WINDS or key[0][1] not in "1234":
            raise ValueError("等待局数和计分板")
        if any(row["scores"][seat] is None for seat in SEATS):
            raise ValueError("等待完整计分板")
        return cls(
            key,
            row["remaining_tiles"], tuple(sorted(standing + ((drawn,) if drawn else ()))),
            standing, drawn, SEATS.index(row["active_seat"]) if row.get("active_seat") else None,
            rivers, melds, tuple(row["scores"][seat] for seat in SEATS), row["riichi_sticks"], dora,
            bool(row.get("reaction_prompt")), stick_count_confirmed(row),
        )


@dataclass(frozen=True)
class Position:
    actor: int
    phase: str
    remaining: int
    hand: tuple
    rivers: tuple
    melds: tuple
    scores: tuple
    sticks: int
    dora: tuple
    reaches: tuple
    pending: tuple
    last_draw: str | None = None


def seat_update(values, actor, value):
    return values[:actor] + (value,) + values[actor+1:]


def remove_tiles(hand, tiles):
    remaining = Counter(hand)
    remaining.subtract(tiles)
    if any(count < 0 for count in remaining.values()):
        return None
    return tuple(sorted(remaining.elements()))


def next_meld(position, goal, actor):
    known = position.melds[actor]
    desired = goal.melds[actor]
    if len(known) >= len(desired):
        return None
    upcoming = desired[len(known)]
    return upcoming.before_addition() if upcoming.kind == "kakan" else upcoming


def calls_on(position, goal, source):
    for actor in range(4):
        if actor == source or actor in position.reaches:
            continue
        meld = next_meld(position, goal, actor)
        if meld and meld.kind in {"chi", "pon", "daiminkan"} and meld.source == source:
            yield actor, meld


def needed_draws(position, goal):
    needed = Counter(goal.hand)
    current_own = position.melds[0]
    for index, desired in enumerate(goal.melds[0]):
        if index >= len(current_own):
            needed.update(desired.consumed)
        elif current_own[index].kind == "pon" and desired.kind == "kakan":
            needed[desired.tiles[desired.added]] += 1

    own_river = position.rivers[0]
    for tile, _ in goal.rivers[0][len(own_river):]:
        needed[tile] += 1
    already_thrown = (position.actor == 0 and position.phase == "reaction" and own_river
                      and len(own_river) > len(goal.rivers[0]))
    for actor in range(1, 4):
        for desired in goal.melds[actor][len(position.melds[actor]):]:
            if desired.source != 0 or desired.called_tile is None:
                continue
            if already_thrown and own_river[-1][0] == desired.called_tile:
                already_thrown = False
                continue
            needed[desired.called_tile] += 1
    needed.subtract(position.hand)
    if any(count < 0 for count in needed.values()):
        return ()
    return tuple(needed.elements())


def kan_count(melds):
    return sum(m.kind in {"ankan", "kakan", "daiminkan"} for row in melds for m in row)


def possible_prefix(position, goal):
    if ((goal.remaining is not None and position.remaining < goal.remaining)
            or position.sticks > goal.sticks
            or len(position.dora) > len(goal.dora)
            or any(score < target for score, target in zip(position.scores, goal.scores))):
        return False
    for actor in range(4):
        current = position.rivers[actor]
        desired = goal.rivers[actor]
        if current != desired[:len(current)]:
            if (position.phase != "reaction" or position.actor != actor or not current
                    or current[:-1] != desired[:len(current)-1]
                    or not any(m.called_tile == current[-1][0] for _, m in calls_on(position, goal, actor))):
                return False
        for index, group in enumerate(position.melds[actor]):
            if index >= len(goal.melds[actor]):
                return False
            wanted = goal.melds[actor][index]
            if group != wanted and (wanted.kind != "kakan" or group != wanted.before_addition()):
                return False
    return True


def is_goal(position, goal):
    return ((not goal.reacting or (position.phase == "reaction" and position.actor != 0))
            and (goal.drawn is None or
             (position.actor == 0 and position.phase == "discard" and position.last_draw == goal.drawn))
            and position.remaining == goal.remaining and position.hand == goal.hand
            and position.rivers == goal.rivers and position.melds == goal.melds
            and position.scores == goal.scores and position.sticks == goal.sticks and position.dora == goal.dora)


def update_markers(position, goal):
    """Carry public riichi payments and indicators into the next player event."""
    scores, sticks, pending, dora = position.scores, position.sticks, position.pending, position.dora
    events = []
    for actor in position.pending:
        if goal.scores[actor] == scores[actor] - 1000 and sticks < goal.sticks:
            scores = seat_update(scores, actor, scores[actor] - 1000)
            sticks += 1
            pending = tuple(i for i in pending if i != actor)
            events.append({"type": "reach_accepted", "actor": actor})

    kan_count = sum(m.kind in {"ankan", "kakan", "daiminkan"} for row in position.melds for m in row)
    while len(dora) < min(1 + kan_count, len(goal.dora)):
        indicator = goal.dora[len(dora)]
        events.append({"type": "dora", "dora_marker": indicator})
        dora += (indicator,)
    return replace(position, scores=scores, sticks=sticks, pending=pending, dora=dora), tuple(events)


def draw_step(position, goal, recover_own_draws, infer_missing):
    if position.remaining <= goal.remaining:
        return
    actor = position.actor
    if actor == 0:
        draws = needed_draws(position, goal)
        if recover_own_draws:
            # The visible draw belongs to the final turn, even when earlier draws were missed.
            final_draw = goal.drawn and position.remaining - 1 == goal.remaining
            if goal.drawn is not None:
                if final_draw:
                    draws = (goal.drawn,) if goal.drawn in draws else ()
                elif goal.drawn in draws:
                    remaining = list(draws)
                    remaining.remove(goal.drawn)
                    draws = remaining
                else:
                    return
            own_river = goal.rivers[0]
            index = len(position.rivers[0])
            if not final_draw and (infer_missing or actor in position.reaches):
                discarded = own_river[index][0] if index < len(own_river) else None
                call_tiles = {meld.called_tile for _, meld in calls_on(position, goal, actor)}
                upcoming = next_meld(position, goal, actor)
                if upcoming is not None and upcoming.kind == "ankan":
                    call_tiles.update(upcoming.tiles)
                if actor in position.reaches and (discarded is not None or call_tiles):
                    draws = [tile for tile in draws if tile == discarded or tile in call_tiles]
                draws = sorted(set(draws), key=lambda tile: (tile not in call_tiles, tile != discarded, tile))
        elif len(draws) != 1:
            return
    else:
        draws = ("?",)
    for tile in dict.fromkeys(draws):
        hand = tuple(sorted((*position.hand, tile))) if actor == 0 else position.hand
        event = {"type": "tsumo", "actor": actor, "pai": tile}
        yield replace(position, phase="discard", remaining=position.remaining-1, hand=hand,
                      last_draw=tile), (event,)


def discard_steps(position, goal, infer_missing, default_tsumogiri):
    actor = position.actor
    current = position.rivers[actor]
    target = goal.rivers[actor]
    paid = (goal.sticks_confirmed and actor not in position.reaches and not any(flag for _, flag in target)
            and actor in riichi_payments(position.scores, goal.scores, position.sticks, goal.sticks))
    calls = {(meld.called_tile, paid) for _, meld in calls_on(position, goal, actor)}
    candidates = set(calls)
    if len(current) < len(target) and current == target[:len(current)]:
        candidates.add(target[len(current)])

    if infer_missing:
        yield from kan_steps(position, goal)
        ordered = sorted(candidates, key=lambda item: (item not in calls, item[0] != position.last_draw, item))
    else:
        ordered = sorted(candidates)
    for tile, sideways in ordered:
        if actor == 0 and actor in position.reaches and tile != position.last_draw:
            continue
        hand = position.hand if actor else remove_tiles(position.hand, [tile])
        if hand is None:
            continue
        declaration = sideways and actor not in position.reaches
        events = ({"type": "reach", "actor": actor},) if declaration else ()
        reach_actors = (*position.reaches, actor) if declaration else position.reaches
        pending = (*position.pending, actor) if declaration else position.pending
        tsumogiri = tile == position.last_draw or (default_tsumogiri and position.last_draw == "?")
        event = {"type": "dahai", "actor": actor, "pai": tile, "tsumogiri": tsumogiri}
        river = seat_update(position.rivers, actor, (*current, (tile, sideways)))
        yield replace(position, phase="reaction", hand=hand, last_draw=None, rivers=river,
                      reaches=reach_actors, pending=pending), (*events, event)

    if not infer_missing:
        yield from kan_steps(position, goal)


def kan_steps(position, goal):
    if position.last_draw is None:
        return
    actor = position.actor
    upcoming = next_meld(position, goal, actor)
    if upcoming is not None and upcoming.kind == "ankan":
        if actor != 0:
            hand = position.hand
        elif actor not in position.reaches or position.last_draw in upcoming.tiles:
            hand = remove_tiles(position.hand, upcoming.tiles)
        else:
            hand = None
        if hand is not None:
            new_melds = seat_update(position.melds, actor, (*position.melds[actor], upcoming))
            event = {"type": "ankan", "actor": actor, "consumed": list(upcoming.tiles)}
            yield replace(position, phase="draw", hand=hand, melds=new_melds, last_draw=None), (event,)

    for index, current_meld in enumerate(position.melds[actor]):
        desired = goal.melds[actor][index]
        if current_meld.kind != "pon" or desired.kind != "kakan":
            continue
        tile = desired.tiles[desired.added]
        hand = position.hand if actor else remove_tiles(position.hand, [tile])
        if hand is not None:
            new_melds = seat_update(position.melds, actor, seat_update(position.melds[actor], index, desired))
            event = {"type": "kakan", "actor": actor, "pai": tile, "consumed": list(current_meld.tiles)}
            yield replace(position, phase="draw", hand=hand, melds=new_melds, last_draw=None), (event,)


def reaction_steps(position, goal, recover_own_draws, infer_missing):
    source = position.actor
    tile = position.rivers[source][-1][0]
    for actor, meld in calls_on(position, goal, source):
        if tile != meld.called_tile or (meld.kind == "chi" and actor != (source+1) % 4):
            continue
        hand = position.hand if actor else remove_tiles(position.hand, meld.consumed)
        if hand is None:
            continue
        new_melds = seat_update(position.melds, actor, (*position.melds[actor], meld))
        new_rivers = seat_update(position.rivers, source, position.rivers[source][:-1])
        event = {"type": meld.kind, "actor": actor, "target": source, "pai": tile,
                 "consumed": list(meld.consumed)}
        yield replace(position, actor=actor, phase="draw" if meld.kind == "daiminkan" else "discard",
                      hand=hand, rivers=new_rivers, melds=new_melds, last_draw=None), (event,)
    if position.rivers[source] == goal.rivers[source][:len(position.rivers[source])]:
        following = replace(position, actor=(source+1) % 4, phase="draw")
        yield from draw_step(following, goal, recover_own_draws, infer_missing)


def reconcile(start, goal, *, infer_missing=False, default_tsumogiri=False):
    """Find an event order consistent with successive stable observations."""
    same_melds = start.melds == goal.melds
    if start.remaining < goal.remaining:
        return None
    # Exact Mahjong conservation law: remaining + total_river_tiles + kans + (phase == "discard")
    # is invariant across all legal tsumo, dahai, chi, pon, and kan transitions.
    start_invariant = start.remaining + sum(map(len, start.rivers)) + kan_count(start.melds) + int(start.phase == "discard")
    goal_base = goal.remaining + sum(map(len, goal.rivers)) + kan_count(goal.melds)
    phase_bit = start_invariant - goal_base
    if phase_bit not in (0, 1):
        return None
    if goal.reacting and phase_bit != 0:
        return None
    if goal.drawn is not None and phase_bit != 1:
        return None

    recover_own_draws = same_melds or infer_missing
    require_unique = same_melds and not infer_missing
    frontier = [(start, ())]
    visited = None if require_unique else {}
    solution = None
    budget = 512 if require_unique else 1024
    for _ in range(budget):
        if not frontier:
            break
        current, events = frontier.pop()
        if not possible_prefix(current, goal):
            continue
        current, markers = update_markers(current, goal)
        events += markers
        if is_goal(current, goal):
            if solution is None:
                solution = current, events
            elif solution[1] != events:
                return None if require_unique else (*solution, True)
            continue
        if visited is not None:
            seen = visited.get(current, 0)
            if seen >= 2:
                continue
            visited[current] = seen + 1
        if current.phase == "reaction":
            choices = reaction_steps(current, goal, recover_own_draws, infer_missing)
        elif current.phase == "discard":
            choices = discard_steps(current, goal, infer_missing, default_tsumogiri)
        else:
            choices = draw_step(current, goal, recover_own_draws, infer_missing)
        frontier.extend((nxt, events + extension) for nxt, extension in reversed(list(choices)))
    if solution is None or (frontier and require_unique):
        return None
    used_default = default_tsumogiri and any(event["type"] == "dahai" and event["actor"] != 0 and event["tsumogiri"]
                                           for event in solution[1])
    return *solution, bool(frontier) or used_default


def opening_state(goal, guess):
    kyoku, honba, dealer = goal.key
    reached = [actor for actor, river in enumerate(goal.rivers) if any(sideways for _, sideways in river)] if guess else []
    reached = reached[:goal.sticks]
    scores = tuple(score + (1000 if actor in reached else 0) for actor, score in enumerate(goal.scores))
    sticks = goal.sticks - len(reached)
    begin = {"type": "start_kyoku", "bakaze": WINDS[kyoku[0]], "dora_marker": goal.dora[0],
             "kyoku": int(kyoku[1]), "honba": honba, "kyotaku": sticks, "oya": dealer,
             "scores": list(scores), "tehais": [list(goal.standing), *([["?"] * 13 for _ in range(3)])]}
    start = Position(dealer, "draw", 70, tuple(sorted(goal.standing)), ((),)*4, ((),)*4,
                     scores, sticks, goal.dora[:1], (), ())
    return start, ({"type": "start_game", "id": 0}, begin)


def wall_candidates(goal, row):
    # Each kan accounts for an extra draw. A chi or pon removes a discard
    # from the river and replaces the caller's draw, so those effects cancel.
    kan = sum(m.kind in {"ankan", "kakan", "daiminkan"} for groups in goal.melds for m in groups)
    after_discard = 70 - sum(map(len, goal.rivers)) - kan
    pending_draw = len(goal.hand) == 14 - 3 * len(goal.melds[0]) or any(
        row.get("closed_tile_counts", {}).get(seat) == 14 - 3 * len(goal.melds[actor])
        for actor, seat in enumerate(SEATS)
    )
    estimated = after_discard - int(pending_draw)
    possible = (estimated,) if goal.drawn is not None else (estimated, after_discard - int(not pending_draw))
    order = (goal.remaining, *possible) if goal.remaining in possible else (*possible, goal.remaining)
    return tuple(value for value in dict.fromkeys(order) if isinstance(value, int) and 0 <= value <= 70)


def restore_riichi(goal, previous):
    rivers = list(goal.rivers)
    paid = riichi_payments(previous.scores, goal.scores, previous.sticks, goal.sticks) if goal.sticks_confirmed else set()
    for actor, river in enumerate(rivers):
        prior = previous.rivers[actor]
        for index, ((tile, _), (old_tile, sideways)) in enumerate(zip(river, prior)):
            if tile != old_tile:
                break
            if sideways and not any(flag for _, flag in river):
                rivers[actor] = seat_update(river, index, (tile, True))
                break
        newly_paid = actor in paid and actor not in previous.reaches
        if newly_paid and river and not any(flag for _, flag in rivers[actor]):
            if len(river) > len(prior):
                index = len(prior)
                rivers[actor] = seat_update(river, index, (river[index][0], True))
            elif previous.phase == "reaction" and previous.actor == actor and river == prior:
                rivers[actor] = seat_update(river, len(river) - 1, (river[-1][0], True))
    return replace(goal, rivers=tuple(rivers))


def with_honba(events, honba):
    if events and events[1]["honba"] != honba:
        return events[:1] + ({**events[1], "honba": honba},) + events[2:]
    return events


def reuse_table_identity(row, key, position):
    if row.get("status") not in {"visible", "inconclusive"} or (row.get("round") and row.get("dealer")):
        return row
    rivers = row.get("rivers", {})
    if key and position and row.get("honba") in (None, key[1]) and row.get("dealer") in (None, SEATS[key[2]]):
        matching_round = row.get("round") == key[0] or (row.get("round") is None and row.get("kyoku") == int(key[0][1]))
        if matching_round and tuple(row.get("dora_indicators", ()))[:1] == position.dora[:1]:
            for actor, seat in enumerate(SEATS):
                prior = position.rivers[actor]
                current = rivers.get(seat, ())
                if len(current) < len(prior) or any(a != b["pai"] for (a, _), b in zip(prior, current)):
                    break
            else:
                if any(position.rivers) or row.get("round") == key[0] and row.get("remaining_tiles") in (69, 70):
                    return {**row, "round": key[0], "dealer": SEATS[key[2]]}
    if row.get("dealer") is None and row.get("remaining_tiles") == 69 and not any(row.get("melds", {}).values()):
        first = [seat for seat, river in rivers.items() for _ in river]
        if len(first) == 1 and rivers[first[0]][0].get("pai") is not None:
            return {**row, "dealer": first[0]}
        if not first and row.get("hand") and (row.get("drawn") or len(row["hand"]) == 14):
            return {**row, "dealer": "self"}
    return row


def reuse_scores(row, position):
    """Keep the last balanced point ledger through in-round display and OCR errors."""
    if sum(position.scores) + 1000 * position.sticks != 100000:
        return row
    scores = tuple(row.get("scores", {}).get(seat) for seat in SEATS)
    money = row.get("riichi_sticks")
    debits = tuple(old - new if new is not None else None for old, new in zip(position.scores, scores))
    already_paid = set(position.reaches) - set(position.pending)
    if (all(change in (0, 1000) for change in debits) and money == position.sticks + debits.count(1000)
            and not any(debits[actor] for actor in already_paid)):
        return row

    declared = confirmed_screen_riichi(row)
    eligible = {actor for actor, seat in enumerate(SEATS)
                if actor in position.pending or (seat in declared and actor not in position.reaches)}
    paid = {actor for actor in eligible if debits[actor] == 1000}
    visible_sticks = row.get("riichi_sticks_ocr", money)
    if visible_sticks == position.sticks + len(eligible) and all(debits[actor] in (None, 0, 1000) for actor in eligible):
        paid = eligible
    recovered = tuple(score - (1000 if actor in paid else 0) for actor, score in enumerate(position.scores))
    checks = [check for check in row.get("checks", ()) if check != "score_and_riichi_stick_total_conflict"]
    status = row.get("status")
    if status == "inconclusive" and not checks and row.get("checks"):
        status = "visible"
    return {**row, "scores": dict(zip(SEATS, recovered)), "riichi_sticks": position.sticks + len(paid),
            "status": status, "checks": checks}


def reuse_known_tiles(row, position):
    groups = row.get("melds", {})
    meld_counts = row.get("meld_counts", {})
    repaired_melds = None
    for actor, seat in enumerate(SEATS):
        if actor == 0:
            continue
        known = position.melds[actor]
        if not known or seat not in groups:
            continue
        try:
            visible = tuple(Meld.from_visible(group) for group in groups[seat])
        except (KeyError, ValueError, TypeError):
            continue
        expected = meld_counts.get(seat)
        ordered_known = iter(known)
        if (len(visible) < len(known) and expected in (None, len(known))
                and all(any(group.matches(prior) for prior in ordered_known) for group in visible)):
            if repaired_melds is None:
                repaired_melds = dict(groups)
            repaired_melds[seat] = [group.visible() for group in known]
    if repaired_melds is not None:
        row = {**row, "melds": repaired_melds}
        refresh_checks(row)
        groups = repaired_melds

    checks = set(row.get("checks", ()))
    if not checks or not checks <= {"unread_tiles", "more_than_four_copies"}:
        return row
    if any(len(groups.get(seat, ())) != len(position.melds[actor]) for actor, seat in enumerate(SEATS)):
        return row
    rivers = {}
    for actor, seat in enumerate(SEATS):
        river = row["rivers"][seat]
        prior = position.rivers[actor]
        prefix_matches = len(river) >= len(prior) and all(entry["pai"] in (tile, None) for entry, (tile, _) in zip(river, prior))
        rivers[seat] = [({**entry, "pai": prior[index][0]} if prefix_matches and index < len(prior) and entry["pai"] is None else entry)
                        for index, entry in enumerate(river)]
    hand = row.get("hand")
    if "more_than_four_copies" in checks and hand and None not in hand:
        tiles = (*hand, row.get("drawn"), *row.get("dora_indicators", ()),
                 *(entry["pai"] for river in rivers.values() for entry in river),
                 *(tile for melds in groups.values() for meld in melds for tile in meld["tiles"]))
        extras = Counter(tile.removesuffix("r") for tile in tiles if tile)
        corrections = []
        for actor, seat in enumerate(SEATS):
            prior, current = position.rivers[actor], rivers[seat]
            if len(current) < len(prior):
                continue
            differences = [(index, known) for index, (entry, (known, _)) in enumerate(zip(current, prior))
                           if entry["pai"] != known]
            if len(differences) == 1:
                index, known = differences[0]
                wrong = current[index]["pai"]
                stable_row = len(prior) >= 3 or (index < len(prior) - 1 and len(current) == len(prior))
                if stable_row and wrong and extras[wrong.removesuffix("r")] > 4 and extras[known.removesuffix("r")] < 4:
                    corrections.append((seat, index, known))
        if len(corrections) == 1:
            seat, index, known = corrections[0]
            rivers[seat][index] = {**rivers[seat][index], "pai": known}
    dora = [tile if tile is not None or index >= len(position.dora) else position.dora[index]
            for index, tile in enumerate(row.get("dora_indicators", ()))]
    public = [*dora, *(entry["pai"] for river in rivers.values() for entry in river),
              *(tile for melds in groups.values() for meld in melds for tile in meld["tiles"])]
    if row.get("drawn_slot"):
        public.append(row.get("drawn"))
    if not hand or None in hand or None in public:
        return row
    if any(count > 4 for count in Counter(tile.removesuffix("r") for tile in (*hand, *public)).values()):
        return row
    return {**row, "status": "visible", "checks": [], "rivers": rivers, "dora_indicators": dora}


def refresh_checks(reading):
    hand = reading.get("hand")
    melds = reading.get("melds", {})
    tiles = [*(hand or ()), *reading.get("dora_indicators", ())]
    tiles.extend(entry["pai"] for river in reading.get("rivers", {}).values() for entry in river)
    tiles.extend(tile for groups in melds.values() for group in groups for tile in group["tiles"])
    if reading.get("drawn_slot"):
        tiles.append(reading.get("drawn"))
    checks = set(reading.get("checks", ())) - {"unread_tiles", "more_than_four_copies", "hand_and_meld_count_conflict"}
    if hand is None or None in tiles:
        checks.add("unread_tiles")
    if any(count > 4 for count in Counter(tile.removesuffix("r") for tile in tiles if tile).values()):
        checks.add("more_than_four_copies")
    standing = 13 - 3 * len(melds.get("self", ()))
    if hand and len(hand) not in (standing, standing + 1):
        checks.add("hand_and_meld_count_conflict")
    reading["checks"] = sorted(checks)
    reading["status"] = "inconclusive" if checks else "visible"


def drawn_or_standing_count(row):
    return len(row.get("hand") or ()) + bool(row.get("drawn_slot") or row.get("drawn"))


def empty_opening_table(row):
    rivers = row.get("rivers", {})
    return (row.get("remaining_tiles") in (69, 70) and len(rivers) == len(SEATS) and not any(rivers.values())
            and not any(row.get("melds", {}).values()) and not any(row.get("meld_counts", {}).values())
            and drawn_or_standing_count(row) in (0, 13, 14))


def discard_context_matches(row, decision, *, require_public_tiles=False):
    if not decision or decision[1:3] != (0, "discard") or row.get("reaction_prompt"):
        return False
    dealer = row.get("dealer")
    if dealer not in SEATS or decision[0] != (row.get("round"), row.get("honba"), SEATS.index(dealer)):
        return False
    if drawn_or_standing_count(row) != len(decision[4]):
        return False
    reaches = {SEATS[actor] for actor in decision[7]}
    if confirmed_screen_riichi(row) - reaches:
        return False
    sticks = row.get("riichi_sticks_ocr", row.get("riichi_sticks"))
    if sticks is not None and sticks > decision[9]:
        return False
    for actor, seat in enumerate(SEATS):
        river = row.get("rivers", {}).get(seat)
        groups = row.get("melds", {}).get(seat)
        if river is None or groups is None or len(river) != len(decision[5][actor]) or len(groups) != len(decision[6][actor]):
            return False
        if require_public_tiles:
            if any(entry.get("pai") not in (None, tile) for entry, (tile, _) in zip(river, decision[5][actor])):
                return False
            try:
                if any(not Meld.from_visible(group).matches(known) for group, known in zip(groups, decision[6][actor])):
                    return False
            except (KeyError, ValueError, TypeError):
                return False
    dora = row.get("dora_indicators", ())
    return len(dora) == len(decision[10]) and (
        not require_public_tiles or all(at in (None, known) for at, known in zip(dora, decision[10]))
    )


def infer_own_call(row, position, standing, present, expected):
    source = position.actor
    source_river = position.rivers[source]
    rivers = row.get("rivers", {})
    if (position.phase != "reaction" or source == 0 or not source_river or row.get("reaction_prompt")
            or row.get("drawn_slot") or row.get("drawn") or row.get("active_seat") not in (None, "self")
            or expected != len(present) + 1 or len(standing) != 14 - 3 * expected):
        return None
    for actor, seat in enumerate(SEATS):
        expected_river = position.rivers[actor][:-1] if actor == source else position.rivers[actor]
        if tuple(entry.get("pai") for entry in rivers.get(seat, ())) != tuple(tile for tile, _ in expected_river):
            return None
        if actor != 0:
            groups = row.get("melds", {}).get(seat, ())
            if list(groups) != [group.visible() for group in position.melds[actor]]:
                return None
    current, previous = Counter(standing), Counter(position.hand)
    removed = tuple(sorted((previous - current).elements()))
    if current - previous or len(removed) != 2:
        return None
    called = source_river[-1][0]
    bases = [tile.removesuffix("r") for tile in (called, *removed)]
    if len(set(bases)) == 1:
        kind = "pon"
    elif (source == 3 and all(len(tile) == 2 and tile[1] == bases[0][1] for tile in bases)
          and len(set(bases)) == 3 and int(max(bases)[0]) - int(min(bases)[0]) == 2):
        kind = "chi"
    else:
        return None
    relation = {3: 0, 2: 1, 1: 2}[source]
    tiles = (*removed[:relation], called, *removed[relation:])
    return Meld(kind, tiles, source, relation, None)


def reuse_own_tiles(row, position):
    """Complete an own discard or call only when the visible changes determine it."""
    standing = row.get("hand") or ()
    rivers = row.get("rivers", {})
    melds = row.get("melds", {})
    if "self" not in rivers or "self" not in melds:
        return row
    known = position.melds[0]
    try:
        visible = tuple(Meld.from_visible(group) for group in melds["self"])
    except (KeyError, ValueError, TypeError):
        return row
    expected = row.get("meld_counts", {}).get("self")
    size = drawn_or_standing_count(row)
    before_count = 13 - 3 * len(known)
    ordered_known = iter(known)
    if visible != known and len(visible) <= len(known) and all(
        any(group.matches(prior) for prior in ordered_known) for group in visible
    ):
        if len(visible) == len(known) or (expected in (None, len(known)) and size in (before_count, before_count + 1)
                                          and len(row.get("dora_indicators", ())) == len(position.dora)):
            row = {**row, "melds": {**melds, "self": [group.visible() for group in known]}}
            visible = known
    if standing and None not in standing and visible == known and expected == len(known) + 1:
        call = infer_own_call(row, position, standing, visible, expected)
        if call is not None:
            row = {**row, "melds": {**melds, "self": [group.visible() for group in (*known, call)]}}

    old_river, current_river = position.rivers[0], rivers["self"]
    if all(entry.get("pai") in (None, tile) for entry, (tile, _) in zip(current_river, old_river)):
        repaired = list(current_river)
        for index, (entry, (tile, _)) in enumerate(zip(current_river, old_river)):
            if entry.get("pai") is None:
                repaired[index] = dict(entry, pai=tile)
        if (position.actor == 0 and position.phase == "discard" and visible == known and expected in (None, len(known))
                and not row.get("drawn_slot") and not row.get("drawn") and standing and None not in standing
                and len(current_river) == len(old_river) + 1 and current_river[-1].get("pai") is None):
            current, previous = Counter(standing), Counter(position.hand)
            removed = list((previous - current).elements())
            if not current - previous and len(removed) == 1:
                repaired[-1] = dict(current_river[-1], pai=removed[0])
        if repaired != current_river:
            row = {**row, "rivers": {**rivers, "self": repaired}}
    if row.get("rivers") is not rivers or row.get("melds") is not melds:
        refresh_checks(row)
    return row


class RoundTracker:
    """Keep a history consistent with the visible table, with defaults for missed actions."""

    def __init__(self):
        self.key = None
        self.position = None
        self.opening = None
        self.opening_inferred = False
        self.history = ()
        self.synchronized = False
        self.missed_reading = False
        self.history_inferred = False
        self.honba_provisional = False
        self.reading = None
        self.prepared_reading = None
        self.checkpoints = deque(maxlen=3)

    @property
    def inferred_history(self):
        return self.history_inferred or self.honba_provisional

    @property
    def decision_position(self):
        if self.position is None:
            return None
        p = self.position
        return self.key, p.actor, p.phase, p.remaining, p.hand, p.rivers, p.melds, p.reaches, p.scores, p.sticks, p.dora

    def current_frame(self, row):
        prepared = self.prepared_reading
        if (prepared is not None and prepared.get("captured_ns") == row.get("captured_ns")
                and prepared.get("source_hwnd") == row.get("source_hwnd")):
            return prepared
        return row

    def observe(self, row):
        self.synchronized = False
        self.reading = self.prepared_reading = None
        row = reuse_table_identity(row, self.key, self.position)
        new_deal = self.position and any(self.position.rivers) and empty_opening_table(row)
        continuing = (self.key and not new_deal and row.get("round") == self.key[0]
                      and row.get("dealer") == SEATS[self.key[2]])
        honba_read = row.get("honba")
        provisional = honba_read is None and (not continuing or self.honba_provisional)
        correct_honba = continuing and self.honba_provisional and honba_read is not None
        if honba_read is None and row.get("round") and row.get("dealer"):
            row = {**row, "honba": self.key[1] if continuing else 0}
        if continuing and self.position and (row.get("honba") == self.key[1] or correct_honba):
            row = reuse_scores(row, self.position)
            row = reuse_own_tiles(row, self.position)
            row = reuse_known_tiles(row, self.position)
        self.prepared_reading = row
        try:
            goal = View.from_reading(row)
        except (KeyError, ValueError, TypeError, IndexError) as error:
            self.missed_reading = True
            return str(error) if isinstance(error, ValueError) else "等待完整牌局"

        same_round = self.key == goal.key or correct_honba
        # A higher OCR value alone cannot start a new round. A deal clears the rivers.
        if same_round and self.position and self.position.remaining < 60 and empty_opening_table(row):
            same_round = False
        if same_round and self.position is not None:
            goal = restore_riichi(goal, self.position)
        bases = []
        if same_round and self.position is not None:
            opening = self.opening
            history = self.history
            if correct_honba:
                history = with_honba(history, goal.key[1])
                opening = (opening[0], with_honba(opening[1], goal.key[1]))
            bases.append((self.position, history, opening, self.opening_inferred,
                          self.missed_reading, self.history_inferred))
            if not correct_honba and not possible_prefix(self.position, goal):
                # A corrected river tile or meld can invalidate the latest
                # history without invalidating the preceding turns.
                for checkpoint in reversed(self.checkpoints):
                    if possible_prefix(checkpoint[0], goal):
                        bases.append(checkpoint)
            if opening and opening[0] != self.position:
                bases.append((*opening, opening, self.opening_inferred, True, self.opening_inferred))
        if len(goal.standing) in (13, 14) and not goal.melds[0] and not (len(goal.standing) == 14 and goal.drawn):
            has_unmarked_draw = len(goal.standing) == 14
            guess = has_unmarked_draw or bool(goal.rivers[0]) or any(sideways for river in goal.rivers for _, sideways in river)
            opening = opening_state(replace(goal, standing=goal.standing[:13]), guess)
            bases.append((*opening, opening, guess, guess, guess))

        remaining_values = wall_candidates(goal, row)
        for start, events, opening, opening_inferred, missed, inferred in bases:
            for remaining in remaining_values:
                adjusted = replace(goal, remaining=remaining)
                missed_turns = start.remaining - remaining > 1
                infer_missing = missed or missed_turns
                if not infer_missing:
                    aligned = reconcile(start, adjusted)
                    infer_missing = aligned is None
                if infer_missing:
                    aligned = reconcile(start, adjusted, infer_missing=True, default_tsumogiri=missed_turns)
                if aligned is not None:
                    break
            else:
                continue
            break
        else:
            self.missed_reading = True
            return "正在按当前牌面恢复"
        if not same_round or correct_honba or (self.position is not None and start != self.position):
            self.checkpoints.clear()
        elif self.position is not None and aligned[0] != self.position:
            self.checkpoints.append((self.position, self.history, self.opening, self.opening_inferred,
                                     True, self.history_inferred))
        self.key, self.opening = goal.key, opening
        self.honba_provisional = provisional
        self.opening_inferred = opening_inferred
        self.position, suffix, used_default = aligned
        self.history = events + suffix
        self.history_inferred = inferred or used_default
        self.missed_reading = False
        self.synchronized = True
        self.reading = {**row, "remaining_tiles": self.position.remaining}
        if self.position.phase == "reaction" and self.position.actor != 0 and row.get("reaction_prompt"):
            return None
        if self.position.phase == "discard" and self.position.actor == 0:
            return None
        return "等待你出牌"
