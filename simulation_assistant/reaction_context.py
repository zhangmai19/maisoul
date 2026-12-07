"""Build a limited Mortal input when the full reaction history is unavailable."""

from collections import Counter

from round_tracker import SEATS, WINDS
from snapshot_advice import screen_hand


def opponent_discard(actor, tile):
    return ({"type": "tsumo", "actor": actor, "pai": "?"},
            {"type": "dahai", "actor": actor, "pai": tile, "tsumogiri": True})


def partial_reaction_history(reading):
    hand = screen_hand(reading)
    target = reading.get("reaction_discard")
    dora = tuple(tile for tile in reading.get("dora_indicators", ()) if tile)
    melds = reading.get("melds", {})
    own_melds = melds.get("self", ())
    if not hand or not target or not dora or len(hand) != 13 - 3 * len(own_melds):
        return ()
    seat, tile = target
    if seat not in SEATS[1:] or not tile:
        return ()
    actor = SEATS.index(seat)
    rivers = reading.get("rivers", {})
    own_discards = [entry["pai"] for entry in rivers.get("self", ()) if entry.get("pai")]
    opening = list(hand)
    used = Counter(item.removesuffix("r") for item in (*hand, *dora, tile))
    for groups in melds.values():
        for group in groups:
            used.update(item.removesuffix("r") for item in group["tiles"] if item)
    events = []
    for group in own_melds:
        kind, tiles = group["type"], tuple(group["tiles"])
        if None in tiles or kind not in {"chi", "pon", "daiminkan", "ankan", "kakan"}:
            return ()
        if kind == "ankan":
            opening.extend(tiles[:-1])
            events.extend(({"type": "tsumo", "actor": 0, "pai": tiles[-1]},
                           {"type": "ankan", "actor": 0, "consumed": list(tiles)}))
        else:
            source = group.get("from")
            called_index, added_index = group.get("called_idx"), group.get("added_idx")
            if source not in SEATS[1:] or called_index is None or (kind == "kakan" and added_index is None):
                return ()
            called = tiles[called_index]
            consumed = [card for index, card in enumerate(tiles) if index not in (called_index, added_index)]
            opening.extend(consumed)
            source_actor = SEATS.index(source)
            events.extend(opponent_discard(source_actor, called))
            events.append({"type": "pon" if kind == "kakan" else kind, "actor": 0,
                           "target": source_actor, "pai": called, "consumed": consumed})
            if kind != "daiminkan":
                forbidden = {called.removesuffix("r")}
                if kind == "chi":
                    first, _, last = sorted(int(card[0]) for card in tiles)
                    rank = int(called[0])
                    if rank == first and last < 9:
                        forbidden.add(f"{last + 1}{called[1]}")
                    if rank == last and first > 1:
                        forbidden.add(f"{first - 1}{called[1]}")
                discard = next((item for item in own_discards if item.removesuffix("r") not in forbidden
                                and used[item.removesuffix("r")] < 4), None)
                if discard is None:
                    return ()
                own_discards.remove(discard)
                used[discard.removesuffix("r")] += 1
                opening.append(discard)
                events.append({"type": "dahai", "actor": 0, "pai": discard, "tsumogiri": False})
            if kind == "kakan":
                added = tiles[added_index]
                events.extend(({"type": "tsumo", "actor": 0, "pai": added},
                               {"type": "kakan", "actor": 0, "pai": added, "consumed": [called, *consumed]}))
        if kind in {"ankan", "kakan", "daiminkan"}:
            discard = next((item for item in own_discards if used[item.removesuffix("r")] < 4), None)
            if discard is None:
                return ()
            own_discards.remove(discard)
            used[discard.removesuffix("r")] += 1
            events.extend(({"type": "tsumo", "actor": 0, "pai": discard},
                           {"type": "dahai", "actor": 0, "pai": discard, "tsumogiri": True}))
    if len(opening) != 13 or any(count > 4 for count in used.values()):
        return ()
    kyoku = reading.get("round") or "东1局"
    dealer = reading.get("dealer")
    scores = reading.get("scores", {})
    begin = {"type": "start_kyoku", "bakaze": WINDS.get(kyoku[0], "E"), "dora_marker": dora[0],
             "kyoku": int(kyoku[1]) if len(kyoku) > 1 and kyoku[1] in "1234" else 1,
             "honba": reading.get("honba") or 0, "kyotaku": reading.get("riichi_sticks") or 0,
             "oya": SEATS.index(dealer) if dealer in SEATS else 0,
             "scores": [scores.get(player) if scores.get(player) is not None else 25000 for player in SEATS],
             "tehais": [opening, *([["?"] * 13 for _ in range(3)])]}
    events.extend({"type": "dora", "dora_marker": marker} for marker in dora[1:])
    return ({"type": "start_game", "id": 0}, begin, *events, *opponent_discard(actor, tile))
