"""Translate successive public Mahjong Soul screenshots to a consistent MJAI history."""

from collections import Counter
from dataclasses import dataclass, replace

SEATS = ("self", "right", "across", "left")
WINDS = {"东": "E", "南": "S", "西": "W", "北": "N", "東": "E"}


@dataclass(frozen=True)
class Meld:
    kind: str
    tiles: tuple
    source: int | None
    called: int | None
    added: int | None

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
    remaining: int
    hand: tuple
    standing: tuple
    drawn: str | None
    active: int | None
    rivers: tuple
    melds: tuple
    scores: tuple
    sticks: int
    dora: tuple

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
        melds = tuple(
            tuple(Meld(m["type"], tuple(m["tiles"]), SEATS.index(m["from"]) if m.get("from") else None,
                       m.get("called_idx"), m.get("added_idx")) for m in row["melds"][seat])
            for seat in SEATS
        )
        rivers = tuple(tuple((entry["pai"], entry["riichi"]) for entry in row["rivers"][seat])
                       for seat in SEATS)
        if (not dora or any(None in m.tiles for group in melds for m in group)
                or (row.get("drawn_slot") and drawn is None)):
            raise ValueError("等待完整牌面")
        if any(m.kind == "kakan" and m.added is None for group in melds for m in group):
            raise ValueError("等待加杠牌面")
        return cls(
            (row["round"], row["honba"], SEATS.index(row["dealer"])),
            row["remaining_tiles"], tuple(sorted(standing + ((drawn,) if drawn else ()))),
            standing, drawn, SEATS.index(row["active_seat"]) if row.get("active_seat") else None,
            rivers, melds, tuple(row["scores"][seat] for seat in SEATS), row["riichi_sticks"], dora,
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
        if actor == source:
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


def possible_prefix(position, goal):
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
    return ((goal.drawn is None or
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


def draw_step(position, goal):
    if position.remaining <= goal.remaining:
        return
    actor = position.actor
    if actor == 0:
        draws = needed_draws(position, goal)
        # Multiple unseen player draws cannot be unambiguously ordered.
        if len(draws) != 1:
            return
        tile = draws[0]
        hand = tuple(sorted((*position.hand, tile)))
    else:
        tile = "?"
        hand = position.hand
    event = {"type": "tsumo", "actor": actor, "pai": tile}
    yield replace(position, phase="discard", remaining=position.remaining-1, hand=hand,
                  last_draw=(tile if actor == 0 else None)), (event,)


def discard_steps(position, goal):
    actor = position.actor
    current = position.rivers[actor]
    target = goal.rivers[actor]
    candidates = set()
    if len(current) < len(target) and current == target[:len(current)]:
        candidates.add(target[len(current)])
    for _, meld in calls_on(position, goal, actor):
        candidates.add((meld.called_tile, False))

    for tile, sideways in sorted(candidates):
        hand = position.hand if actor else remove_tiles(position.hand, [tile])
        if hand is None:
            continue
        declaration = sideways and actor not in position.reaches
        events = ({"type": "reach", "actor": actor},) if declaration else ()
        reach_actors = (*position.reaches, actor) if declaration else position.reaches
        pending = (*position.pending, actor) if declaration else position.pending
        event = {"type": "dahai", "actor": actor, "pai": tile,
                 "tsumogiri": actor == 0 and tile == position.last_draw}
        river = seat_update(position.rivers, actor, (*current, (tile, sideways)))
        yield replace(position, phase="reaction", hand=hand, last_draw=None, rivers=river,
                      reaches=reach_actors, pending=pending), (*events, event)

    upcoming = next_meld(position, goal, actor)
    if upcoming is not None and upcoming.kind == "ankan":
        hand = position.hand if actor else remove_tiles(position.hand, upcoming.tiles)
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


def reaction_steps(position, goal):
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
    yield from draw_step(replace(position, actor=(source+1) % 4, phase="draw"), goal)


def reconcile(start, goal):
    """Find an event order consistent with successive stable observations."""
    if start.remaining - goal.remaining not in range(9):
        return None
    frontier = [(start, ())]
    visited = set()
    while frontier and len(visited) < 512:
        current, events = frontier.pop()
        if current in visited or not possible_prefix(current, goal):
            continue
        visited.add(current)
        current, markers = update_markers(current, goal)
        events += markers
        if is_goal(current, goal):
            return current, events
        if current.phase == "reaction":
            choices = reaction_steps(current, goal)
        elif current.phase == "discard":
            choices = discard_steps(current, goal)
        else:
            choices = draw_step(current, goal)
        frontier.extend((nxt, events + extension) for nxt, extension in reversed(list(choices)))
    return None


class RoundTracker:
    """Keep only synchronized histories and never infer a private opponent draw."""

    def __init__(self):
        self.key = None
        self.position = None
        self.history = ()
        self.synchronized = False

    @property
    def decision_position(self):
        if self.position is None:
            return None
        p = self.position
        return self.key, p.actor, p.phase, p.remaining, p.hand, p.rivers, p.melds

    def observe(self, row):
        self.synchronized = False
        try:
            goal = View.from_reading(row)
        except (KeyError, ValueError, TypeError, IndexError) as error:
            return str(error) if isinstance(error, ValueError) else "等待完整牌局"

        if self.key != goal.key or (self.position and goal.remaining > self.position.remaining + 3):
            self.key, self.position, self.history = goal.key, None, ()
        if self.position is None:
            if (len(goal.standing) != 13 or goal.rivers[0] or goal.melds[0] or
                    len(goal.dora) != 1 or goal.remaining < 65 or
                    any(sideways for river in goal.rivers for _, sideways in river)):
                return "等下一局起手牌，以同步牌局"
            kyoku, honba, dealer = goal.key
            begin = {"type": "start_kyoku", "bakaze": WINDS[kyoku[0]], "dora_marker": goal.dora[0],
                     "kyoku": int(kyoku[1]), "honba": honba, "kyotaku": goal.sticks, "oya": dealer,
                     "scores": list(goal.scores),
                     "tehais": [list(goal.standing), *([["?"] * 13 for _ in range(3)])]}
            start = Position(dealer, "draw", 70, tuple(sorted(goal.standing)), ((),)*4, ((),)*4,
                             goal.scores, goal.sticks, goal.dora, (), ())
            events = ({"type": "start_game", "id": 0}, begin)
        else:
            start, events = self.position, self.history

        aligned = reconcile(start, goal)
        if aligned is None:
            return "等待牌局动作同步"
        self.position, suffix = aligned
        self.history = events + suffix
        self.synchronized = True
        if self.position.phase == "reaction" and self.position.actor != 0 and row.get("reaction_prompt"):
            return None
        if self.position.phase == "discard" and self.position.actor == 0 and goal.active in (0, None):
            return None
        return "等待你出牌"
