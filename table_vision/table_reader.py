"""Read visible fields from a stable screenshot of the calibrated four-player layout."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from itertools import product
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if (ROOT / "hand_recognizer.py").is_file():
    sys.path.insert(0, str(ROOT))
else:
    ROOT = Path(__file__).resolve().parent

from closed_counts import infer_meld_counts, read_closed_counts
from hand_recognizer import find_tiles, replay_identifier
from meld_geometry import MELD_STRIPS, warp_meld_strip
from meld_reader import MeldReader
from river_geometry import ROWS, SIZE, TILE_WIDTH, TILE_HEIGHT, face_fraction, upright_tile, warp_row
from scoreboard import read_scoreboard
from tile_templates import classify, glyph, template_bank

DORA_SLOTS = tuple((30 + index * 56, 49, 80 + index * 56, 125) for index in range(5))
WIND_TEMPLATES = {"东": "1.png", "南": "9.png"}
WIND_REGION = (915, 388, 948, 421)
WIND_CORNERS = {
    "self": (800, 498, 851, 535), "right": (1070, 497, 1120, 535),
    "across": (1062, 321, 1110, 348), "left": (812, 320, 860, 351),
}
TURN_REGIONS = {
    "self": (903, 504, 1019, 520), "right": (1067, 382, 1089, 460),
    "across": (899, 332, 1017, 348), "left": (832, 380, 856, 461),
}
COUNTERS = {
    "kyoku": ((949, 388, 971, 421), "cyan", {1: ("1.png",), 2: ("7.png",), 3: ("9.png",), 4: ("8.png",)}),
    "riichi_sticks": ((110, 136, 150, 176), "white", {0: ("1.png", "7.png"), 2: ("6.png", "8.png")}),
    "honba": ((247, 136, 290, 176), "white", {0: ("1.png", "8.png"), 1: ("4.png", "7.png"), 2: ("6.png",)}),
}


def normalize_frame(image):
    if abs(image.width / image.height - SIZE[0] / SIZE[1]) > .015:
        raise ValueError("Expected a full-frame screenshot in the calibrated view")
    return image.convert("RGB").resize(SIZE, Image.Resampling.BILINEAR)


def open_frame(path):
    with Image.open(path) as image:
        return normalize_frame(image)

DEFAULT_EXTRA_TILES = {
    "8.png": [{"tile": "5m", "source": "river", "seat": "across", "row": 2,
               "box": [0, 0, 73, 58], "rotate": 270}],
    "10.png": [{"tile": "5pr", "source": "meld", "seat": "left", "box": [624, 83, 679, 157]}],
}


def read_calibration(root):
    path = root / "calibration.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def references(root, excluded):
    labels = json.loads((root / "hand_labels.json").read_text(encoding="utf-8"))
    calibration = read_calibration(root)
    rivers_path = root / calibration.get("river_labels", "table_vision/river_labels.json")
    rivers = json.loads(rivers_path.read_text(encoding="utf-8")) if rivers_path.exists() else {}
    overlays = calibration.get("extra_tiles", DEFAULT_EXTRA_TILES)
    for name, recorded in labels.items():
        if name in excluded:
            continue
        im = open_frame(root / name)
        tiles, _ = find_tiles(im)
        codes = recorded["standing"] + ([recorded["drawn"]] if recorded["drawn"] else [])
        if len(tiles) != len(codes):
            raise ValueError(f"Unexpected hand geometry in reference {name}")
        yield from zip(codes, tiles)
        for extra in overlays.get(name, ()):
            source = extra["source"]
            if source == "river":
                area = warp_row(im, ROWS[extra["seat"]][extra["row"]])
            elif source == "meld":
                area = warp_meld_strip(im, MELD_STRIPS[extra["seat"]])
            elif source == "image":
                area = im
            else:
                raise ValueError(f"Unknown calibration tile source: {source}")
            patch = area.crop(extra["box"])
            yield extra["tile"], patch.rotate(extra.get("rotate", 0), expand=True)
        for seat, rows in rivers.get(name, {}).items():
            for index, codes in enumerate(rows):
                strip = warp_row(im, ROWS[seat][index])
                for slot, code in enumerate(codes.split()):
                    yield code, upright_tile(strip, slot * TILE_WIDTH)


def read_face(tile, templates, *, hand=False):
    feature = glyph(tile, horizontal_margin=.02, vertical_margin=.02) if hand else glyph(tile)
    best, distance, margin = classify(feature, templates)
    if best is None or distance > .085 or margin < .0003:
        return None
    if best in {"5m", "5mr"}:
        # Only the red five has a red numeral in the top half.
        return "5mr" if feature[1, :24].mean() > .11 else "5m"
    return best


def read_hand(image, templates):
    try:
        crops, drawn = find_tiles(image)
    except ValueError:
        return {"hand": None, "drawn": None, "drawn_slot": None}
    tiles = [read_face(crop, templates, hand=True) for crop in crops]
    if not tiles:
        return {"hand": None, "drawn": None, "drawn_slot": None}
    if drawn:
        return {"hand": tiles[:-1], "drawn": tiles[-1], "drawn_slot": True}
    return {"hand": tiles, "drawn": None, "drawn_slot": False}


def read_sideways(row, start, templates):
    width = 73
    candidate = row.crop((start + 1, 0, start + width - 1, TILE_HEIGHT))
    if face_fraction(candidate.crop((6, 16, candidate.width - 6, 57))) < .40:
        return None
    # The rotated tile is wider and exposes table above or below its top face.
    foot = face_fraction(candidate.crop((7, 66, candidate.width - 7, 74)))
    crown = face_fraction(candidate.crop((7, 1, candidate.width - 7, 9)))
    if min(foot, crown) > .18:
        return None
    best = None
    for top in (0, 8, 12, 15):
        for height in (52, 57):
            patch = candidate.crop((0, top, candidate.width, top + height))
            for direction in (Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_270):
                tile = patch.transpose(direction)
                code, cost, margin = classify(glyph(tile), templates)
                if code is not None and cost < .041 and margin > .002 and (best is None or cost < best[0]):
                    best = (cost, code)
    return (width, best[1]) if best is not None else None


def read_river_tile(strip, start, templates):
    first = upright_tile(strip, start)
    primary = glyph(first)
    best, distance, margin = classify(primary, templates)
    if best is None:
        return None
    glyph_used = primary
    if best != "P" and (distance > .026 or margin < .001):
        # Small perspective errors can make a tile edge part of the glyph.
        # Only replace the reading when a second crop produces a strong match.
        for shift, (inset_x, inset_y) in product(
            (0, -2, 2, -4, 4, 6, -6),
            ((.14, .08), (.10, .04), (.06, .12), (.17, .12), (.14, .04)),
        ):
            candidate = upright_tile(strip, start + shift)
            feature = glyph(candidate, horizontal_margin=inset_x, vertical_margin=inset_y)
            tile, cost, separation = classify(feature, templates)
            if tile not in {None, "P"} and cost < min(.022, distance * .85) and separation > .006:
                best, distance, margin, glyph_used = tile, cost, separation, feature
                if cost < .005:
                    break
    if distance > .085 or margin < .0003:
        return None
    if best in {"5m", "5mr"}:
        return "5mr" if glyph_used[1, :24].mean() > .11 else "5m"
    return best


def has_highlighted_river_face(tile):
    # Choosing a tile tints matching discards blue without changing their shapes.
    red, green, blue = np.asarray(tile, dtype=np.int16).transpose(2, 0, 1)
    shaded_face = ((blue > 166) & (green > 126) & (red > 65)
                   & (blue - red > 21) & (blue - red < 110)
                   & (blue - green > 5) & (green - red > 10))
    return float(shaded_face.mean()) >= .50


def read_rivers(image, templates):
    rivers = {}
    for seat, rows in ROWS.items():
        river = []
        rotated = False
        for row_index, points in enumerate(rows):
            limit = 6 if row_index < 2 else 10
            strip = warp_row(image, points, limit + 1)
            cursor = 0
            for _ in range(limit):
                tile = upright_tile(strip, cursor)
                if face_fraction(tile) < .39 and not has_highlighted_river_face(tile):
                    break
                seen = read_river_tile(strip, cursor, templates)
                side = read_sideways(strip, cursor, templates) if not rotated else None
                if side is not None:
                    width, label = side
                    river.append({"pai": label, "riichi": True})
                    cursor += width
                    rotated = True
                else:
                    river.append({"pai": seen, "riichi": False})
                    cursor += TILE_WIDTH
            if len(river) < 6 * (row_index + 1):
                break
        rivers[seat] = river
    return rivers


def read_dora(image, templates):
    return [
        read_face(crop, templates)
        for region in DORA_SLOTS
        if face_fraction(crop := image.crop(region)) >= .39
    ]


def cyan_shape(image):
    pixels = np.asarray(image, dtype=np.int16)
    red, green, blue = pixels.transpose(2, 0, 1)
    return (green > 80) & (green - red > 27) & (blue - red > 27)


def normalized_symbol(image, color):
    mask = cyan_shape(image) if color == "cyan" else np.asarray(image).min(axis=2) > 154
    ink = Image.fromarray(mask.astype(np.uint8) * 255)
    bounds = ink.getbbox()
    if bounds is None:
        return None
    ink = ink.crop(bounds)
    if ink.width < 5 or ink.height < 10:
        return None
    return np.asarray(ink.resize((32, 48), Image.Resampling.BILINEAR), dtype=np.float32) / 255


def number_templates(root, counters=COUNTERS):
    frames = {name: open_frame(root / name) for _, _, labels in counters.values()
              for names in labels.values() for name in names}
    templates = {}
    for key, (region, color, labels) in counters.items():
        templates[key] = [(value, normalized_symbol(frames[name].crop(region), color))
                          for value, names in labels.items() for name in names]
    # Both counters use the same font; the scene with a single honba supplies a one.
    templates["riichi_sticks"] += [(value, ink) for value, ink in templates["honba"] if value == 1]
    return templates


def match_symbol(symbol, references, cutoff):
    if symbol is None:
        return None
    candidates = [(float(np.abs(symbol - expected).mean()), code)
                  for code, expected in references if expected is not None]
    if not candidates:
        return None
    distance, code = min(candidates)
    return code if distance < cutoff else None


def dominant_indicator(image, regions, color, threshold):
    fractions = []
    for seat, region in regions.items():
        pixels = np.asarray(image.crop(region), dtype=np.int16)
        red, green, blue = pixels.transpose(2, 0, 1)
        if color == "red":
            mask = (red > 98) & (red - green > 46) & (red - blue > 40)
        else:
            mask = (red > 235) & (green > 177) & (green - blue > 36)
        fractions.append((float(mask.mean()), seat))
    fractions.sort(reverse=True)
    score, label = fractions[0]
    return label if score > threshold and score > fractions[1][0] * 2 else None


def table_fields(image, number_bank, wind_bank, tesseract, pool, counters=COUNTERS):
    fields = read_scoreboard(image, tesseract, pool)
    for key, (region, color, _) in counters.items():
        fields[key] = match_symbol(normalized_symbol(image.crop(region), color), number_bank[key], .20)
    wind = match_symbol(normalized_symbol(image.crop(WIND_REGION), "cyan"), wind_bank, .18)
    fields["round"] = f"{wind}{fields['kyoku']}局" if fields["kyoku"] is not None and wind is not None else None
    fields["dealer"] = dominant_indicator(image, WIND_CORNERS, "red", .14)
    fields["active_seat"] = dominant_indicator(image, TURN_REGIONS, "gold", .19)
    return fields


def consistency_checks(result):
    issues = []
    own = result["hand"] or []
    visible = [*own, *result["dora_indicators"]]
    if result["drawn_slot"]:
        visible.append(result["drawn"])
    for river in result["rivers"].values():
        visible.extend(tile["pai"] for tile in river)
    for melds in result["melds"].values():
        for meld in melds:
            visible.extend(meld["tiles"])
    if None in visible or result["hand"] is None or None in result["closed_tile_counts"].values():
        issues.append("unread_tiles")
    counts = Counter(tile.removesuffix("r") for tile in visible if tile is not None)
    if any(value > 4 for value in counts.values()):
        issues.append("more_than_four_copies")
    if own:
        standing_count = 13 - 3 * len(result["melds"]["self"])
        if len(own) not in (standing_count, standing_count + 1):
            issues.append("hand_and_meld_count_conflict")
    if result["riichi_sticks"] is not None and sum(result["scores"].values()) + 1000 * result["riichi_sticks"] != 100000:
        issues.append("score_and_riichi_stick_total_conflict")
    return issues


class TableReader:
    """Process a sequence of frames using one initialized set of recognizers."""

    def __init__(self, reference_root, tesseract, excluded=None):
        templates = template_bank(references(reference_root, excluded or set()))
        self.templates = templates
        self.tesseract = tesseract
        config = read_calibration(reference_root)
        overrides = config.get("numbers", {})
        self.counters = {
            name: (box, color, {int(value): frames for value, frames in overrides.get(name, known).items()})
            for name, (box, color, known) in COUNTERS.items()
        }
        self.numbers = number_templates(reference_root, self.counters)
        self.winds = [(wind, normalized_symbol(open_frame(reference_root / name).crop(WIND_REGION), "cyan"))
                      for wind, name in config.get("round_winds", WIND_TEMPLATES).items()]
        self.meld_reader = MeldReader(templates)
        self.pool = ThreadPoolExecutor(max_workers=5)
        self.previous_round = None
        self.previous_remaining = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.pool.shutdown(cancel_futures=True)
        self.meld_reader.__exit__(exc_type, exc, traceback)

    def read(self, image, name=None):
        table = table_fields(image, self.numbers, self.winds, self.tesseract, self.pool, self.counters)
        stable = table["remaining_tiles"] is not None and all(value is not None for value in table["scores"].values())
        result = {"image": name, "status": "visible" if stable else "unavailable", **table}
        if not stable:
            return result
        result.update(read_hand(image, self.templates))
        result["rivers"] = read_rivers(image, self.templates)
        result["dora_indicators"] = read_dora(image, self.templates)
        round_key = (table["round"], table["honba"], table["dealer"])
        remaining = table["remaining_tiles"]
        if round_key != self.previous_round or (self.previous_remaining is not None and remaining > self.previous_remaining):
            self.meld_reader.reset()
        self.previous_round, self.previous_remaining = round_key, remaining
        counts = infer_meld_counts(image, result["hand"], result["drawn_slot"])
        result["melds"] = self.meld_reader.read(image, counts)
        result["closed_tile_counts"] = read_closed_counts(
            image, result["melds"], result["active_seat"], result["hand"], result["drawn_slot"]
        )
        result["riichi"] = {seat: any(tile["riichi"] for tile in river)
                            for seat, river in result["rivers"].items()}
        result["checks"] = consistency_checks(result)
        if result["checks"]:
            result["status"] = "inconclusive"
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--references", type=Path, default=ROOT)
    parser.add_argument("--tesseract", default=shutil.which("tesseract"))
    parser.add_argument("--exclude-replay", action="append", metavar="IMAGE_NAME", default=[],
                        help="Exclude all training images from the same replay as this named reference")
    args = parser.parse_args()
    if not args.tesseract:
        parser.error("Install Tesseract or pass --tesseract.")
    labels = json.loads((args.references / "hand_labels.json").read_text(encoding="utf-8"))
    missing = set(args.exclude_replay) - labels.keys()
    if missing:
        parser.error(f"Reference not found: {', '.join(sorted(missing))}")
    replay_ids = {replay_identifier(name, labels[name]) for name in args.exclude_replay}
    excluded = {name for name, spec in labels.items() if replay_identifier(name, spec) in replay_ids}
    with TableReader(args.references, args.tesseract, excluded) as reader:
        for path in args.images:
            result = reader.read(open_frame(path), path.name)
            print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
