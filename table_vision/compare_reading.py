"""Compare one screenshot result to the public part of a matching replay snapshot."""

import argparse
import json
from pathlib import Path

MELD_FIELDS = ("type", "tiles", "called", "called_idx", "added_idx", "from")
TABLE_FIELDS = ("round", "honba", "riichi_sticks", "remaining_tiles", "dealer", "dora_indicators", "hand", "drawn")


def visible_melds(groups):
    return [{key: group[key] for key in MELD_FIELDS if key in group} for group in groups]


def compare(reading, snapshot):
    fields = [(field, snapshot[field], reading.get(field)) for field in TABLE_FIELDS]
    if snapshot["last_action"]["type"] == "RecordDealTile":
        fields.append(("active_seat", snapshot["last_action"]["seat"], reading.get("active_seat")))
    for seat, expected in snapshot["players"].items():
        for field, section in (("score", "scores"), ("riichi", "riichi"), ("closed_tile_count", "closed_tile_counts")):
            fields.append((f"{seat}.{field}", expected[field], reading.get(section, {}).get(seat)))
        river = [{k: tile[k] for k in ("pai", "riichi")} for tile in expected["river"]]
        fields.append((f"{seat}.river", river, reading.get("rivers", {}).get(seat)))
        fields.append((f"{seat}.melds", visible_melds(expected["melds"]),
                       reading.get("melds", {}).get(seat)))
    missing_or_wrong = {field: {"expected": expected, "read": actual}
                        for field, expected, actual in fields if expected != actual}
    mismatches = list(reading.get("checks", []))
    river_count = sum(len(player["river"]) for player in snapshot["players"].values())
    meld_count = sum(len(player["melds"]) for player in snapshot["players"].values())
    return {"pass": not missing_or_wrong and not mismatches and reading.get("status") == "visible",
            "fields": len(fields), "river_tiles": river_count, "meld_groups": meld_count,
            "differences": missing_or_wrong, "failed_checks": mismatches}


def compare_benchmark(readings, benchmark):
    snapshots = benchmark["snapshots"]
    settlements = benchmark.get("settlements", {})
    by_image = {}
    for reading in readings:
        image = reading["image"]
        if image in by_image:
            raise ValueError(f"Duplicate screenshot result: {image}")
        by_image[image] = reading

    expected = snapshots.keys() | settlements.keys()
    missing = sorted(expected - by_image.keys())
    extra = sorted(by_image.keys() - expected)
    frames = {image: compare(by_image[image], replay)
              for image, replay in snapshots.items() if image in by_image}
    for image, event in settlements.items():
        if image in by_image:
            status = by_image[image].get("status")
            frames[image] = {"pass": status == "unavailable", "expected": "unavailable",
                             "read": status, "replay_event": event}
    stable = [frames[image] for image in snapshots if image in frames]
    return {
        "pass": not missing and not extra and all(frame["pass"] for frame in frames.values()),
        "stable_frames_passed": sum(frame["pass"] for frame in stable),
        "stable_frames_expected": len(snapshots),
        "fields_checked": sum(frame["fields"] for frame in stable),
        "river_tiles_checked": sum(frame["river_tiles"] for frame in stable),
        "meld_groups_checked": sum(frame["meld_groups"] for frame in stable),
        "missing": missing,
        "extra": extra,
        "frames": frames,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reading", type=Path, help="Screenshot results in JSON or newline-delimited JSON")
    parser.add_argument("snapshot", type=Path, help="Public replay snapshot or screenshot benchmark")
    args = parser.parse_args()
    reading = args.reading.read_text(encoding="utf-8")
    snapshot = json.loads(args.snapshot.read_text(encoding="utf-8"))
    if "snapshots" in snapshot:
        rows = [json.loads(line) for line in reading.splitlines() if line.strip()]
        result = compare_benchmark(rows, snapshot)
    else:
        result = compare(json.loads(reading), snapshot)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
