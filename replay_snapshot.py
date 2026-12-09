"""Extract the public table state and the selected player's hand from one replay event."""

import argparse
import json
from pathlib import Path

SEATS = ("self", "right", "across", "left")


WIND_NAMES = "东南西北"


def tile_code(tile):
    if tile.endswith("z"):
        return "ESWNPFC"[int(tile[0]) - 1]
    if tile.startswith("0"):
        return f"5{tile[1]}r"
    return tile


def tile_order(tile):
    if len(tile) == 1:
        return (3, "ESWNPFC".index(tile), False)
    return ("mps".index(tile[1]), int(tile[0]), tile.endswith("r"))


def build_snapshot(replay, round_data, events, viewpoint):
    if viewpoint is None:
        head = replay["head"]
        viewpoint = next((player["seat"] for player in head["players"]
                          if player.get("accountId") == head.get("accountId")), 0)

    def relative(seat):
        return SEATS[(seat - viewpoint) % 4]

    start = events[0]["data"]
    dealer = start["ju"]
    hands = [[tile_code(tile) for tile in start[f"tiles{seat}"]] for seat in range(4)]
    draws = [hand[-1] if len(hand) == 14 else None for hand in hands]
    scores = list(start["scores"])
    sticks = start["liqibang"]
    wall = round_data["leftTileCountStart"]
    doras = [tile_code(tile) for tile in round_data["dorasStart"]]
    rivers, melds = [[] for _ in SEATS], [[] for _ in SEATS]
    riichi = [False] * 4

    for event in events:
        data, kind = event["data"], event["type"]
        payment = data.get("liqi")
        if payment and "seat" in payment:
            scores[payment["seat"]] = payment["score"]
            sticks = payment["liqibang"]
        if "left_tile_count" in data:
            wall = data["left_tile_count"]
        if data.get("doras"):
            doras = [tile_code(tile) for tile in data["doras"]]
        seat = data.get("seat")
        if kind == "RecordDealTile":
            draws[seat] = tile_code(data["tile"])
            hands[seat].append(draws[seat])
        elif kind == "RecordDiscardTile":
            tile = tile_code(data["tile"])
            hands[seat].remove(tile)
            draws[seat] = None
            reach = bool(data.get("is_liqi") or data.get("is_wliqi"))
            riichi[seat] |= reach
            rivers[seat].append({"pai": tile, "tsumogiri": data.get("moqie", False), "riichi": reach})
        elif kind == "RecordChiPengGang":
            call = ("chi", "pon", "daiminkan")[data["type"]]
            tiles = [tile_code(tile) for tile in data["tiles"]]
            source_index, source = next((i, source) for i, source in enumerate(data["froms"]) if source != seat)
            called = tiles.pop(source_index)
            for tile in tiles:
                hands[seat].remove(tile)
            rivers[source].pop()
            offset = (source - seat) % 4
            called_index = 0 if call == "chi" else {1: len(tiles), 2: 1, 3: 0}[offset]
            tiles.insert(called_index, called)
            melds[seat].append({"type": call, "tiles": tiles, "called": called, "called_idx": called_index,
                                "from": relative(source), "from_rel": offset})
        elif kind == "RecordAnGangAddGang":
            tile = tile_code(data["tiles"])
            base = tile.removesuffix("r")
            if data["type"] == 3:
                tiles = [held for held in hands[seat] if held.removesuffix("r") == base]
                for held in tiles:
                    hands[seat].remove(held)
                melds[seat].append({"type": "ankan", "tiles": sorted(tiles, key=tile_order),
                                    "called": None, "called_idx": None, "from": None, "from_rel": None})
            else:
                group = next(group for group in melds[seat] if group["type"] == "pon"
                             and group["called"].removesuffix("r") == base)
                held = next(held for held in hands[seat] if held.removesuffix("r") == base)
                hands[seat].remove(held)
                added_index = group["called_idx"] + 1
                group["tiles"].insert(added_index, held)
                group.update(type="kakan", added_idx=added_index)
            draws[seat] = None

    hand = hands[viewpoint].copy()
    drawn = draws[viewpoint]
    if drawn:
        hand.remove(drawn)
    seat = events[-1]["data"].get("seat")
    return {
        "replay_uuid": replay["uuid"], "raw_round_index": round_data["index"], "raw_step": events[-1]["step"],
        "viewpoint_seat": viewpoint, "round": f"{WIND_NAMES[start['chang']]}{dealer + 1}局",
        "honba": start["ben"], "riichi_sticks": sticks, "remaining_tiles": wall,
        "dealer": relative(dealer), "dora_indicators": doras, "hand": sorted(hand, key=tile_order), "drawn": drawn,
        "last_action": {"type": events[-1]["type"], "seat": relative(seat) if seat is not None else None},
        "players": {relative(i): {"wind": WIND_NAMES[(i - dealer) % 4], "score": scores[i], "riichi": riichi[i],
                                  "closed_tile_count": len(hands[i]), "river": rivers[i], "melds": melds[i]}
                    for i in range(4)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--round-index", type=int, required=True, help="Exporter round index")
    parser.add_argument("--step", type=int, required=True, help="Inclusive raw replay event step")
    parser.add_argument("--seat", type=int, choices=range(4), help="Override the exported perspective")
    parser.add_argument("--output", type=Path, required=True, help="Write the JSON to a new file")
    args = parser.parse_args()

    replay = json.loads(args.replay.read_text(encoding="utf-8-sig"))
    round_data = next((r for r in replay["rounds"] if r.get("index") == args.round_index), None)
    if round_data is None:
        parser.error("The requested round index does not exist")
    events = [e for e in round_data["events"] if e["step"] <= args.step]
    if not events or events[-1]["step"] != args.step:
        parser.error("The step must refer to an event in the selected round")
    if events[-1]["type"] in {"RecordHule", "RecordNoTile", "RecordLiuJu"}:
        parser.error("Choose a step before end-of-round settlement")

    result = build_snapshot(replay, round_data, events, args.seat)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
