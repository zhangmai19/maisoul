"""Rank legal discards from the current screen when history cannot be replayed."""

from collections import Counter

from round_tracker import SEATS, post_call_forbidden, post_call_turn, self_sideways_plausible


def screen_hand(reading):
    standing = reading.get("hand")
    drawn = reading.get("drawn")
    if not standing or None in standing or (reading.get("drawn_slot") and drawn is None):
        return None
    hand = (*standing, drawn) if drawn else tuple(standing)
    if any(count > 4 for count in Counter(tile.removesuffix("r") for tile in hand).values()):
        return None
    return hand


def legal_reach_discards(reading, scores, discard_stats):
    hand = screen_hand(reading)
    if not hand:
        return ()
    # Only the post-discard shanten is needed. Keep the model's ordering of the valid tiles.
    return tuple(choice for choice in scores
                 if choice.tile in hand and discard_stats(
                     {"human_hand": hand}, choice.tile, visible=[4] * 34)["shanten"] == 0)


def snapshot_discards(reading, tile_names, count_visible, discard_stats):
    if reading.get("status") not in {"visible", "inconclusive"} or reading.get("reaction_prompt"):
        return []
    hand = screen_hand(reading)
    if not hand or len(hand) % 3 != 2 or any(tile not in tile_names for tile in hand):
        return []
    drawn = reading.get("drawn")
    if not drawn and reading.get("active_seat") != "self" and not post_call_turn(reading):
        return []

    rivers = reading.get("rivers", {})
    melds = reading.get("melds", {})
    own_melds = melds.get("self", ())
    if len(hand) != 14 - 3 * len(own_melds):
        return []
    closed = all(group["type"] == "ankan" for group in own_melds)
    reached = closed and (
        self_sideways_plausible(reading)
        or (bool(reading.get("riichi", {}).get("self")) and not (reading.get("riichi_sticks") == 0))
    )
    legal = ({drawn} if drawn else set()) if reached else set(hand)
    if not drawn and own_melds:
        last = own_melds[-1]
        called = last.get("called")
        if not called or last["type"] not in {"chi", "pon"} or None in last["tiles"]:
            return []
        forbidden = post_call_forbidden(last)
        legal = {tile for tile in legal if tile.removesuffix("r") not in forbidden}
    if not legal:
        return []

    board = {
        "human_hand": hand,
        "discards": [[tile for tile in rivers.get(seat, ()) if tile.get("pai") in tile_names] for seat in SEATS],
        "melds": [[{"tiles": [tile for tile in group["tiles"] if tile in tile_names]} for group in melds.get(seat, ())]
                  for seat in SEATS],
        "dora_markers": [tile for tile in reading.get("dora_indicators", ()) if tile in tile_names],
    }
    visible = count_visible(board)
    rankings = [(tile, discard_stats(board, tile, visible=visible)) for tile in legal]
    rankings.sort(key=lambda item: (item[1]["shanten"], -item[1]["ukeire"], item[0].endswith("r"), item[0]))
    options = [{"label": "切 " + tile_names[tile], "_tile": tile, "detail": f"{stats['shanten']} 向听 · {stats['ukeire']} 张"}
               for tile, stats in rankings[:3]]
    remaining = reading.get("remaining_tiles")
    if reached or not drawn or remaining is None:
        return options
    closed = all(group["type"] == "ankan" for group in own_melds)
    points = reading.get("scores", {}).get("self")
    if closed and remaining >= 4 and points is not None and points >= 1000 and rankings[0][1]["shanten"] == 0:
        options.append({"label": "立直", "detail": "可选"})
    kans = sum(group["type"] in {"ankan", "kakan", "daiminkan"} for groups in melds.values() for group in groups)
    if remaining > 0 and kans < 4:
        counts = Counter(tile.removesuffix("r") for tile in hand)
        for tile, count in sorted(counts.items()):
            if count == 4:
                options.append({"label": "暗杠 " + tile_names[tile], "detail": "可选"})
        for group in own_melds:
            if group["type"] == "pon" and group.get("called") and counts[group["called"].removesuffix("r")]:
                options.append({"label": "加杠 " + tile_names[group["called"]], "detail": "可选"})
    return options


def snapshot_reactions(reading, tile_names):
    if not reading.get("reaction_prompt"):
        return []
    options = [{"label": "跳过", "detail": "可选"}]
    hand = screen_hand(reading)
    target = reading.get("reaction_discard")
    if not hand or len(hand) % 3 != 1 or not target or reading.get("riichi", {}).get("self"):
        return options
    seat, tile = target
    if tile not in tile_names or reading.get("remaining_tiles") == 0:
        return options
    base = tile.removesuffix("r")
    counts = Counter(tile.removesuffix("r") for tile in hand)
    if seat == "left" and len(base) == 2:
        for start in range(max(1, int(base[0]) - 2), min(int(base[0]), 7) + 1):
            run = [f"{rank}{base[1]}" for rank in range(start, start + 3)]
            consumed = [pai for pai in run if pai != base]
            forbidden = {base}
            if base == run[0] and start + 3 <= 9:
                forbidden.add(f"{start + 3}{base[1]}")
            elif base == run[-1] and start > 1:
                forbidden.add(f"{start - 1}{base[1]}")
            if all(counts[pai] for pai in consumed) and any(
                count > consumed.count(pai) and pai not in forbidden for pai, count in counts.items()
            ):
                options.append({"label": "吃 " + "、".join(tile_names[pai] for pai in run), "detail": "可选"})
    if counts[base] >= 2 and len(hand) > counts[base]:
        options.append({"label": "碰 " + tile_names[tile], "detail": "可选"})
    kans = sum(group["type"] in {"ankan", "kakan", "daiminkan"}
               for groups in reading.get("melds", {}).values() for group in groups)
    if counts[base] >= 3 and kans < 4:
        options.append({"label": "杠 " + tile_names[tile], "detail": "可选"})
    return options[1:] + options[:1]
