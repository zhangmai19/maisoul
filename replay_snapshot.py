"""Extract the public table state and the selected player's hand from one replay event."""

import argparse
import json
from pathlib import Path
import sys

SEATS = ("self", "right", "across", "left")


def build_snapshot(replay, round_data, events, viewpoint):
    from board_utils import reconstruct_kyoku_state, rotate_kyoku_state
    from review_paipu import load_paipu_bytes

    # Reuse the same conversion and board logic as the local replay viewer.
    clipped = {"head": replay["head"], "uuid": replay["uuid"],
               "rounds": [{**round_data, "events": events}], "actions": events}
    game = load_paipu_bytes(json.dumps(clipped).encode("utf-8"))
    seat = game["pov_seat"] if viewpoint is None else viewpoint
    board = rotate_kyoku_state(reconstruct_kyoku_state(game["rounds"][0]["events"]), seat)
    wall = next((e["data"]["left_tile_count"] for e in reversed(events)
                 if "left_tile_count" in e["data"]), round_data["leftTileCountStart"])
    hand = board["human_hand"]
    has_draw = board["has_drawn_gap"]
    event = events[-1]
    actor = event["data"].get("seat")
    relative_actor = SEATS[(actor - seat) % 4] if isinstance(actor, int) and 0 <= actor < 4 else None
    melds = []
    for group in board["melds"]:
        clean = []
        for meld in group:
            source = meld.get("from")
            if source is not None:
                meld = {**meld, "from": SEATS[(source - seat) % 4] if 0 <= source < 4 else None}
            clean.append(meld)
        melds.append(clean)
    return {
        "replay_uuid": replay["uuid"], "raw_round_index": round_data["index"], "raw_step": events[-1]["step"],
        "viewpoint_seat": seat, "round": board["round_label"],
        "honba": board["honba"], "riichi_sticks": board["kyotaku"], "remaining_tiles": wall,
        "dealer": SEATS[board["oya"]], "dora_indicators": board["dora_markers"],
        "hand": hand[:-1] if has_draw else hand, "drawn": hand[-1] if has_draw else None,
        "last_action": {"type": event["type"], "seat": relative_actor},
        "players": {name: {"wind": board["seat_winds"][i], "score": board["scores"][i],
                           "riichi": board["riichi_declared"][i], "closed_tile_count": board["opp_hand_counts"][i],
                           "river": [{k: v for k, v in tile.items() if k != "called"}
                                     for tile in board["discards"][i] if not tile.get("called")],
                           "melds": melds[i]} for i, name in enumerate(SEATS)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--round-index", type=int, required=True, help="Exporter round index")
    parser.add_argument("--step", type=int, required=True, help="Inclusive raw replay event step")
    parser.add_argument("--seat", type=int, choices=range(4), help="Override the exported perspective")
    parser.add_argument("--dojo", type=Path, default=Path(__file__).resolve().parent / "vendor" / "konten-dojo")
    parser.add_argument("--output", type=Path, required=True, help="Write the JSON to a new file")
    args = parser.parse_args()
    if not (args.dojo / "review_paipu.py").is_file():
        parser.error("Run git submodule update --init --recursive in maisoul to fetch the replay code.")
    sys.path.insert(0, str(args.dojo))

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
