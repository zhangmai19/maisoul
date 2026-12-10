"""Read visible fields from a stable screenshot of the calibrated four-player layout."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from itertools import product
from pathlib import Path
import shutil
import subprocess
import warnings
import sys

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
if (ROOT / "hand_recognizer.py").is_file():
    sys.path.insert(0, str(ROOT))
else:
    ROOT = Path(__file__).resolve().parent

from closed_counts import infer_meld_counts, read_closed_counts
from hand_recognizer import find_tiles, replay_identifier
from meld_geometry import MELD_STRIPS, warp_meld_strip
from meld_reader import MeldReader
from river_geometry import (ROWS, SIZE, TILE_WIDTH, TILE_HEIGHT, face_fraction, face_profile, river_face_mask, tile_edge,
                            tinted_face_mask, upright_tile, warp_row)
from scoreboard import collect_scoreboard, ocr_digits, read_scoreboard, repair_point_total, submit_scoreboard
from tile_templates import FIVES, balance_tile_light, classify, five_color, glyph, template_bank, TemplateBank

DORA_SLOTS = tuple((30 + index * 56, 49, 80 + index * 56, 125) for index in range(5))
WIND_TEMPLATES = {"东": ("1.png", "7.png", "10.png"), "南": ("9.png",)}
WIND_REGION = (915, 388, 948, 421)
TILE_CODES = {f"{rank}{suit}" for rank in range(1, 10) for suit in "mps"} | set("ESWNPFC") | {"5mr", "5pr", "5sr"}
WIND_CORNERS = {
    "self": (800, 498, 851, 535), "right": (1070, 497, 1120, 535),
    "across": (1062, 321, 1110, 348), "left": (812, 320, 860, 351),
}
TURN_REGIONS = {
    "self": (903, 504, 1019, 520), "right": (1067, 382, 1089, 460),
    "across": (899, 332, 1017, 348), "left": (832, 380, 856, 461),
}
STICK_REGIONS = {
    "self": (891, 511, 1030, 539), "right": (1094, 349, 1128, 486),
    "across": (890, 309, 1034, 339), "left": (788, 350, 824, 481),
}
COUNTERS = {
    "kyoku": ((949, 388, 971, 421), "cyan", {1: ("1.png", "2.png", "4.png"), 2: ("7.png",),
                                            3: ("9.png", "10.png"), 4: ("8.png",)}),
    "riichi_sticks": ((110, 136, 150, 176), "white", {0: ("1.png", "7.png"), 2: ("6.png", "8.png")}),
    "honba": ((247, 136, 290, 176), "white", {0: ("1.png", "8.png"), 1: ("4.png", "7.png"), 2: ("6.png",)}),
}
WHITE_COUNTERS = {"honba": (247, 132, 306, 181), "riichi_sticks": (109, 132, 172, 181)}


def normalize_frame(image):
    if abs(image.width / image.height - SIZE[0] / SIZE[1]) > .015:
        raise ValueError("Expected a full-frame screenshot in the calibrated view")
    return image.convert("RGB").resize(SIZE, Image.Resampling.BILINEAR)


def open_frame(path):
    with Image.open(path) as image:
        return normalize_frame(image)


def optional_reference(root, name):
    try:
        return open_frame(root / name)
    except (OSError, ValueError) as error:
        warnings.warn(f"跳过无法读取的校准截图 {name} · {error}", stacklevel=2)
        return None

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
        im = optional_reference(root, name)
        if im is None:
            continue
        codes = recorded["standing"] + ([recorded["drawn"]] if recorded["drawn"] else [])
        try:
            tiles, _ = find_tiles(im)
        except ValueError:
            tiles = []
        if len(tiles) == len(codes):
            yield from zip(codes, tiles)
        else:
            warnings.warn(f"跳过手牌数与标注不一致的手牌样本 {name}", stacklevel=2)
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
    return five_color(best, feature)


def read_hand(image, templates):
    try:
        crops, drawn, boxes = find_tiles(image, return_boxes=True)
    except ValueError:
        return {"hand": None, "drawn": None, "drawn_slot": None}
    tiles = [read_face(crop, templates, hand=True) for crop in crops]
    if not tiles:
        return {"hand": None, "drawn": None, "drawn_slot": None}
    return {"hand": tiles[:-1] if drawn else tiles, "drawn": tiles[-1] if drawn else None,
            "drawn_slot": drawn, "hand_boxes": boxes, "hand_reference_size": SIZE}


def sideways_match(patch, direction, templates, *, face_crop=False):
    tile = balance_tile_light(patch.transpose(direction))
    feature = glyph(tile, horizontal_margin=.055, vertical_margin=.045) if face_crop else glyph(tile)
    code, cost, margin = classify(feature, templates)
    return five_color(code, feature), cost, margin


def read_sideways(row, profile, start, templates, *, overlapped=False):
    expected_end = start + 74
    end = tile_edge(profile, expected_end, 12)
    candidate = row.crop((start + 1, 0, end - 1, TILE_HEIGHT))
    pixels = np.asarray(candidate, dtype=np.int16)
    surface = river_face_mask(pixels, minimum=96)
    face = surface[:, 7:-7]
    if face[16:57].mean() < .40:
        return None
    # A sideways face has exposed table above or below it even when it is blue or dim.
    foot, crown = face[66:74].mean(), face[1:9].mean()
    if min(foot, crown) > .18:
        if not overlapped or not 67 <= end - start <= 90:
            return None
        # The row above and the side of the horizontal tile can fill both edge bands.
        # Require the wider face and a markedly stronger match in the rotated orientation.
        span = river_face_mask(np.asarray(row.crop((start + 55, 18, end - 3, 61)), dtype=np.int16), minimum=96)
        after = river_face_mask(np.asarray(row.crop((end + 3, 18, end + 12, 61)), dtype=np.int16), minimum=96)
        seam = river_face_mask(np.asarray(row.crop((end - 1, 18, end + 2, 61)), dtype=np.int16), minimum=96)
        if span.mean() < .49 or (after.mean() > .30 and seam.mean() > .38):
            return None
        _, upright_cost, _ = classify(glyph(upright_tile(row, start)), templates)
        matches = []
        for direction in (Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_270):
            for top in (5, 8, 12):
                patch = row.crop((start + 1, top, end - 1, top + 57))
                code, cost, margin = sideways_match(patch, direction, templates)
                if code not in {None, "P"} and cost < .017 and margin > .008 and (upright_cost is None or upright_cost > cost + .015):
                    matches.append((cost, code))
        return (end, min(matches)[1]) if matches else None
    coverage = face.mean(axis=1)
    # Dense red pips can occupy most of the middle of a valid face.
    borders = np.minimum(surface[:, 2:8].mean(axis=1), surface[:, -8:-2].mean(axis=1))
    rows = np.flatnonzero((coverage >= .56) | ((borders >= .68) & (coverage >= .24)))
    measured = None
    if len(rows) >= 23 and 42 <= rows[-1] - rows[0] + 1 <= 65:
        measured = int(rows[0]), int(rows[-1]) + 1
    best = None
    bounds = [(*measured, True)] if measured else []
    bounds.extend((top, top + height, False) for top in (0, 8, 12, 15) for height in (52, 57))
    for right in dict.fromkeys((end, expected_end)):
        for top, bottom, anchored in bounds:
            patch = row.crop((start + 1, top, right - 1, bottom))
            for direction in (Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_270):
                code, cost, margin = sideways_match(patch, direction, templates)
                # A trial crop with clipped ink can look blank. Require the observed face for white dragon.
                if code is None or cost >= .041 or margin <= .002 or (code == "P" and not anchored):
                    continue
                score = cost if anchored else cost + .006
                if best is None or score < best[0]:
                    best = score, code
    if measured is not None:
        # Wide or vertically compressed tiles can miss the normal seam search. Use their actual face band.
        top, bottom = measured
        band = np.asarray(row.crop((0, top + 3, row.width, bottom - 3)), dtype=np.int16)
        band_profile = river_face_mask(band, minimum=96).mean(axis=0)
        revised_start = tile_edge(band_profile, start, 8, leading=True)
        revised_end = tile_edge(band_profile, revised_start + 74, 17)
        if 61 <= revised_end - revised_start <= 92:
            patch = row.crop((revised_start, top, revised_end, bottom))
            for direction in (Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_270):
                code, cost, margin = sideways_match(patch, direction, templates)
                if code is not None and cost < .041 and margin > .003 and (best is None or cost + .003 < best[0]):
                    best = cost + .003, code
                    end = revised_end
            if best is None or best[0] > .026:
                # Wide faces can lose red strokes to the template crop's inset.
                for left, right, direction in product((revised_start, revised_start + 1),
                                                      (revised_end, revised_end + 2),
                                                      (Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_270)):
                    patch = row.crop((left, top, right, bottom))
                    code, cost, margin = sideways_match(patch, direction, templates, face_crop=True)
                    if code in FIVES and cost < .048 and margin > .004 and (best is None or cost + .006 < best[0]):
                        best = cost + .006, code
                        end = revised_end
    if best is not None:
        return end, best[1]
    if measured is not None or (end != expected_end and max(foot, crown) > .55):
        return end, None
    return None


def read_river_tile(strip, start, templates, *, width=TILE_WIDTH, nominal=None):
    first = strip.crop((start, 0, start + width, TILE_HEIGHT))
    primary = glyph(first)
    best, distance, margin = classify(primary, templates)
    if nominal is not None and abs(start - nominal) <= 16 and (start != nominal or width != TILE_WIDTH):
        reference = glyph(upright_tile(strip, nominal))
        alternate, cost, separation = classify(reference, templates)
        if alternate is not None and separation > .001 and (best is None or cost + .003 < distance):
            best, distance, margin, primary = alternate, cost, separation, reference
            start, width = nominal, TILE_WIDTH
    if best is None:
        return None, None
    glyph_used = primary
    if best != "P" and (distance > .026 or margin < .001):
        # Small perspective errors can make a tile edge part of the glyph.
        # Only replace the reading when a second crop produces a strong match.
        for shift, (inset_x, inset_y) in product(
            (0, -2, 2, -4, 4, 6, -6),
            ((.14, .08), (.10, .04), (.06, .12), (.17, .12), (.14, .04)),
        ):
            candidate = strip.crop((start + shift, 0, start + shift + width, TILE_HEIGHT))
            feature = glyph(candidate, horizontal_margin=inset_x, vertical_margin=inset_y)
            tile, cost, separation = classify(feature, templates)
            if tile not in {None, "P"} and cost < min(.022, distance * .85) and separation > .006:
                best, distance, margin, glyph_used = tile, cost, separation, feature
                if cost < .005:
                    break
    if distance > .085 or margin < .0003:
        return None, None
    return five_color(best, glyph_used), distance


def has_highlighted_river_face(tile):
    # Choosing a tile tints matching discards blue without changing their shapes.
    return float(tinted_face_mask(np.asarray(tile, dtype=np.int16)).mean()) >= .50


def read_shifted_row_end(strip, templates, start, nominal):
    """Recover the last upright face using its own center band after a sideways tile."""
    pixels = np.asarray(strip, dtype=np.int16)
    face = river_face_mask(pixels, minimum=96)
    profile = face[16:60].mean(axis=0)
    starts = {max(3, anchor + delta) for anchor in (start, nominal) for delta in (-9, -5, 0, 5, 9)}
    starts.update(tile_edge(profile, anchor, 13, leading=True) for anchor in (start, nominal))
    best = None
    occupied = False
    for left in sorted(starts):
        end = tile_edge(profile, left + TILE_WIDTH, 10)
        if end + 3 > strip.width or not 46 <= end - left <= 66:
            continue
        surface = face[:, left:end]
        rows = np.flatnonzero(surface.mean(axis=1) >= .42)
        if surface[13:63].mean() < .50 or len(rows) < 50:
            continue
        occupied = True
        top, bottom = int(rows[0]), int(rows[-1]) + 1
        bounds = [(0, TILE_HEIGHT)]
        if top > 3 or bottom < TILE_HEIGHT - 3:
            bounds.append((top, bottom))
        for top, bottom in bounds:
            tile = strip.crop((left, top, end, bottom))
            feature = glyph(balance_tile_light(tile, stride=3))
            code, cost, margin = classify(feature, templates)
            if code is None or cost >= .035 or margin < .0015:
                continue
            # A mostly clipped picture can otherwise be classified as a white dragon.
            if code == "P" and surface[top:bottom].mean() < .72:
                continue
            score = cost + .0004 * (abs(left - start) + abs(end - left - TILE_WIDTH))
            if best is None or score < best[0]:
                best = score, five_color(code, feature)
    return occupied, best


def read_river_row(strip, templates, limit, *, lead, rotated, overlapped=False):
    entries = []
    profile = face_profile(strip)
    cursor = tile_edge(profile, lead, 9, leading=True)
    nominal = lead
    shifted_this_row = False
    for index in range(limit):
        side = read_sideways(strip, profile, cursor, templates, overlapped=overlapped) if not rotated else None
        if side is not None:
            cursor, label = side
            nominal = cursor
            entries.append({"pai": label, "riichi": True})
            rotated = True
            shifted_this_row = True
        else:
            if shifted_this_row:
                cursor = tile_edge(profile, cursor, 9, leading=True)
            end = tile_edge(profile, cursor + TILE_WIDTH, 8)
            tile = strip.crop((cursor, 0, end, TILE_HEIGHT))
            occupied = face_fraction(tile) >= .39 or has_highlighted_river_face(tile)
            label, cost = read_river_tile(strip, cursor, templates, width=end - cursor,
                                         nominal=nominal) if occupied else (None, None)
            if shifted_this_row and index == limit - 1 and (cost is None or cost > .010):
                visible, candidate = read_shifted_row_end(strip, templates, cursor, nominal)
                occupied = occupied or visible
                if candidate and (cost is None or candidate[0] + .006 < cost):
                    label = candidate[1]
            if not occupied:
                break
            entries.append({"pai": label, "riichi": False})
            cursor = end
            nominal += TILE_WIDTH
    return entries, rotated


def same_crop_pixels(current, previous, *, tolerance=10):
    return current.shape == previous.shape and int(np.max(np.abs(current - previous))) <= tolerance


def read_rivers(image, templates, cache=None):
    def read_row(seat, index, strip, limit, rotated):
        if cache is None:
            return read_river_row(strip, templates, limit, lead=12, rotated=rotated, overlapped=index > 0)
        key = (seat, index, limit, rotated)
        pixels = strip.tobytes()
        cached = cache.get(key)
        if cached and cached[0] == pixels:
            row = cached[2]
            return [tile.copy() for tile in row[0]], row[1]
        arr = np.asarray(strip, dtype=np.int16)
        if (cached and cached[1] is not None and all(tile["pai"] is not None for tile in cached[2][0])
                and same_crop_pixels(arr, cached[1], tolerance=10)):
            row = cached[2]
            return [tile.copy() for tile in row[0]], row[1]
        row = read_river_row(strip, templates, limit, lead=12, rotated=rotated, overlapped=index > 0)
        cache[key] = (pixels, arr, row)
        return [tile.copy() for tile in row[0]], row[1]

    rivers = {}
    for seat, rows in ROWS.items():
        river = []
        rotated = False
        next_strip = None
        for row_index, points in enumerate(rows):
            limit = 6 if row_index < 2 else 10
            lead = 12
            strip = next_strip if next_strip is not None else warp_row(image, points, limit + 1, pad_left=lead)
            next_strip = None
            entries, rotated = read_row(seat, row_index, strip, limit, rotated)
            river.extend(entries)
            if len(entries) < limit:
                if row_index == 2 or len(entries) != limit - 1:
                    break
                next_limit = 6 if row_index == 0 else 10
                next_strip = warp_row(image, rows[row_index + 1], next_limit + 1, pad_left=lead)
                following, _ = read_row(seat, row_index + 1, next_strip, 1, rotated)
                if not following or following[0]["pai"] is None:
                    break
                # A subsequent row can only start after all six positions here were used.
                river.append({"pai": None, "riichi": False})
        rivers[seat] = river
    return rivers


def read_dora(image, templates):
    indicators = []
    for index, region in enumerate(DORA_SLOTS):
        crop = image.crop(region)
        if face_fraction(crop) >= .39 or has_highlighted_river_face(crop):
            indicators.extend([None] * (index - len(indicators)))
            indicators.append(read_face(crop, templates))
    return indicators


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


def reference_symbols(root, paths, region, color, frames):
    symbols = []
    for name in (paths,) if isinstance(paths, str) else paths:
        if name not in frames:
            frames[name] = optional_reference(root, name)
        if frames[name] is not None:
            symbol = normalized_symbol(frames[name].crop(region), color)
            if symbol is not None:
                symbols.append(symbol)
    return symbols


def number_templates(root, counters=COUNTERS):
    frames = {}
    templates = {}
    for key, (region, color, labels) in counters.items():
        templates[key] = []
        defaults = COUNTERS[key][2]
        for value in sorted(defaults.keys() | labels.keys()):
            samples = reference_symbols(root, labels.get(value, ()), region, color, frames)
            if not samples:
                fallback = [name for name in defaults.get(value, ()) if (root / name).is_file()]
                samples = reference_symbols(root, fallback, region, color, frames)
            templates[key].extend((value, symbol) for symbol in samples)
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


def read_counter(image, box, tesseract, *, color="white"):
    crop = image.crop(box)
    mask = cyan_shape(crop) if color == "cyan" else np.asarray(crop).min(axis=2) > 155
    ink = Image.fromarray(np.uint8(mask) * 255)
    bounds = ink.getbbox()
    if bounds is None or bounds[2] - bounds[0] < 5 or bounds[3] - bounds[1] < 10:
        return None
    ink = ImageOps.invert(ink.crop(bounds))
    scale = 6 if color == "cyan" else 5
    ink = ImageOps.expand(ink.resize((ink.width * scale, ink.height * scale), Image.Resampling.BILINEAR), border=25, fill=255)
    try:
        label = ocr_digits(ink, tesseract, mode="8", alphabet="1234Zz" if color == "cyan" else None)
    except subprocess.SubprocessError:
        return None
    # In the cyan round-number crop, Tesseract reads the stylized 2 as Z or zZ.
    if color == "cyan" and label and label.lower() in {"z", "zz"}:
        return 2
    return int(label) if label and label.isdecimal() and len(label) <= 2 else None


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


def visible_riichi_sticks(image):
    seats = []
    for seat, region in STICK_REGIONS.items():
        pixels = np.asarray(image.crop(region), dtype=np.int16)
        brightest, darkest = pixels.max(axis=2), pixels.min(axis=2)
        foreground = ((brightest - darkest >= 40) & (brightest >= 115)) | (darkest >= 140)
        axis = 1 if seat in {"right", "left"} else 0
        coverage = float((foreground.sum(axis=axis) >= 3).mean())
        density = float(foreground.mean())
        if (density >= .10 and coverage >= .49) or (density >= .075 and coverage >= .62):
            seats.append(seat)
    return seats


def is_west_wind_symbol(symbol):
    """Identify the closed top/bottom box silhouette of cyan '西' when not matched by '东'/'南'."""
    if symbol is None:
        return False
    mean = float(symbol.mean())
    if not (0.25 <= mean <= 0.85):
        return False
    bot_mean = float(symbol[-8:].mean())
    bot_cov = float((symbol[-8:, 3:-3].max(axis=0) > 0.35).mean())
    top_cov = float((symbol[:10, 2:-2].max(axis=0) > 0.35).mean())
    return bot_mean >= 0.35 and bot_cov >= 0.80 and top_cov >= 0.75


def start_table_fields(image, number_bank, wind_bank, tesseract, pool, counters=COUNTERS, score_cache=None,
                       previous_round=None):
    scoreboard_pending = submit_scoreboard(image, tesseract, pool, cache=score_cache)
    fields = {}
    for key, (region, color, _) in counters.items():
        cutoff = .14 if key in WHITE_COUNTERS else .20
        fields[key] = match_symbol(normalized_symbol(image.crop(region), color), number_bank[key], cutoff)
    missing = {key: pool.submit(read_counter, image, box, tesseract)
               for key, box in WHITE_COUNTERS.items() if fields[key] is None}
    if fields["kyoku"] is None:
        missing["kyoku"] = pool.submit(read_counter, image, counters["kyoku"][0], tesseract, color="cyan")
    wind_symbol = normalized_symbol(image.crop(WIND_REGION), "cyan")
    wind = match_symbol(wind_symbol, wind_bank, .18)
    fields["dealer"] = dominant_indicator(image, WIND_CORNERS, "red", .14)
    fields["active_seat"] = dominant_indicator(image, TURN_REGIONS, "gold", .19)
    if (wind is None and wind_symbol is not None and fields["dealer"] is not None
            and previous_round and previous_round[0]):
        if previous_round[0].startswith("西"):
            wind = "西"
        elif previous_round[0] == "南4局" and fields["kyoku"] == 1 and fields["dealer"] != previous_round[2]:
            wind = "西"
    early_round = f"{wind}{fields['kyoku']}局" if fields["kyoku"] in (1, 2, 3, 4) and wind is not None else None
    return scoreboard_pending, fields, missing, wind, early_round, wind_symbol


def finish_table_fields(image, pending, tesseract, pool, score_cache=None):
    scoreboard_pending, fields, missing, wind, _, wind_symbol = pending
    fields.update(collect_scoreboard(scoreboard_pending, cache=score_cache))
    fields.update({key: task.result() for key, task in missing.items()})
    raw_scores = fields["scores"]
    fields["scores"] = repair_point_total(image, raw_scores, fields["riichi_sticks"], tesseract, pool)
    if fields["scores"] != raw_scores:
        fields["score_repairs"] = {seat: [raw_scores[seat], score] for seat, score in fields["scores"].items()
                                  if score != raw_scores[seat]}
    if fields["kyoku"] not in (1, 2, 3, 4):
        fields["kyoku"] = None
    if (wind is None and fields["kyoku"] is not None and fields["dealer"] is not None
            and is_west_wind_symbol(wind_symbol)):
        known_scores = [value for value in fields["scores"].values() if value is not None]
        if len(known_scores) >= 3 and sum(known_scores) <= 130000:
            wind = "西"
    fields["round"] = f"{wind}{fields['kyoku']}局" if fields["kyoku"] is not None and wind is not None else None
    return fields


def table_fields(image, number_bank, wind_bank, tesseract, pool, counters=COUNTERS, score_cache=None):
    pending = start_table_fields(image, number_bank, wind_bank, tesseract, pool, counters, score_cache=score_cache)
    return finish_table_fields(image, pending, tesseract, pool, score_cache=score_cache)


def enforce_unique_red_fives(result):
    """In 4-player Mahjong Soul there is strictly one red five per suit (5mr/5pr/5sr)."""
    anchored = set()
    for tile in (*(result.get("hand") or ()), result.get("drawn"), *result.get("dora_indicators", ())):
        if tile and tile.endswith("r"):
            anchored.add(tile)
    for melds in result.get("melds", {}).values():
        for meld in melds:
            for tile in meld["tiles"]:
                if tile and tile.endswith("r"):
                    anchored.add(tile)
    if not anchored:
        return
    for river in result.get("rivers", {}).values():
        for entry in river:
            tile = entry.get("pai")
            if tile in anchored:
                entry["pai"] = tile[:-1]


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
    if None in visible or result["hand"] is None:
        issues.append("unread_tiles")
    counts = Counter(tile.removesuffix("r") for tile in visible if tile is not None)
    if any(value > 4 for value in counts.values()):
        issues.append("more_than_four_copies")
    if own:
        standing_count = 13 - 3 * len(result["melds"]["self"])
        if len(own) not in (standing_count, standing_count + 1):
            issues.append("hand_and_meld_count_conflict")
    scores = result["scores"].values()
    if result["riichi_sticks"] is not None and None not in scores and sum(scores) + 1000 * result["riichi_sticks"] != 100000:
        issues.append("score_and_riichi_stick_total_conflict")
    return issues


def reconcile_wall_and_rivers(result, previous_wall=None):
    """Apply Mahjong wall conservation unidirectionally and detect occluded rivers.

    Returns (invalidate_wall_cache, river_wall_mismatch).
    - Missing wall or single-digit OCR drops (e.g. 42 -> 2) are repaired from river/meld totals
      provided the inferred wall does not exceed previous_wall within the same round.
    - When OCR wall is valid (>= 10) yet rivers imply a much higher wall (after_discard > wall + 2),
      an animation/panel truncated a river row: preserve OCR wall and flag river_wall_mismatch.
    """
    kans = sum(group["type"] in {"ankan", "kakan", "daiminkan"}
               for groups in result["melds"].values() for group in groups)
    after_discard = 70 - sum(len(river) for river in result["rivers"].values()) - kans
    wall = result.get("remaining_tiles")
    if wall is not None and abs(wall - after_discard) <= 2:
        return False, False
    hand = result.get("hand") or ()
    pending_draw = (bool(result.get("drawn_slot"))
                    or len(hand) == 14 - 3 * len(result["melds"]["self"])
                    or any(result["closed_tile_counts"].get(seat) == 14 - 3 * len(result["melds"][seat])
                           for seat in result["melds"]))
    inferred_wall = after_discard - int(pending_draw)
    within_history = previous_wall is None or inferred_wall <= previous_wall
    valid_inferred = 0 <= inferred_wall <= 70 and within_history
    if wall is None:
        if valid_inferred and not consistency_checks(result):
            result["remaining_tiles"] = inferred_wall
        return True, False
    if wall < after_discard - 2:
        # Single-digit wall OCR truncation (e.g. 42 -> 2, 41 -> 4, 47 -> 7).
        if 0 <= wall < 10 and 10 <= inferred_wall <= 70 and str(wall) in str(inferred_wall) and within_history:
            if previous_wall is not None or not consistency_checks(result):
                result["remaining_tiles"] = inferred_wall
                return True, False
        # Otherwise rivers are truncated/occluded relative to wall OCR: never overwrite wall upward.
        return True, True
    # wall > after_discard + 2: wall OCR is spuriously high relative to visible rivers.
    if valid_inferred and not consistency_checks(result):
        result["remaining_tiles"] = inferred_wall
        return True, False
    return True, True


def profile_symbols(data, field):
    return list(zip(data[f"{field}_labels"].tolist(), data[f"{field}_features"], strict=True))


class TableReader:
    """Process a sequence of frames using one initialized set of recognizers."""

    def __init__(self, reference_root, tesseract, excluded=None):
        self.tesseract = tesseract
        config = read_calibration(reference_root)
        overrides = config.get("numbers", {})
        self.counters = {
            name: (box, color, {int(value): frames for value, frames in overrides.get(name, known).items()})
            for name, (box, color, known) in COUNTERS.items()
        }
        profile = reference_root / "reference-features.npz"
        if profile.is_file() and not (reference_root / "hand_labels.json").is_file():
            if excluded:
                raise ValueError("留出测试需要原始截图和标注")
            with np.load(profile, allow_pickle=False) as data:
                samples = {}
                for tile, feature in zip(data["tile_labels"].tolist(), data["tile_features"], strict=True):
                    samples.setdefault(tile, []).append(feature)
                templates = TemplateBank(samples)
                self.numbers = {name: profile_symbols(data, name) for name in self.counters}
                self.winds = profile_symbols(data, "wind")
        else:
            templates = template_bank(references(reference_root, excluded or set()))
            self.numbers = number_templates(reference_root, self.counters)
            self.winds = []
            frames = {}
            for wind, paths in {**WIND_TEMPLATES, **config.get("round_winds", {})}.items():
                candidates = reference_symbols(reference_root, paths, WIND_REGION, "cyan", frames)
                if not candidates:
                    fallback = [name for name in WIND_TEMPLATES.get(wind, ()) if (reference_root / name).is_file()]
                    candidates = reference_symbols(reference_root, fallback, WIND_REGION, "cyan", frames)
                self.winds.extend((wind, symbol) for symbol in candidates)
        self.templates = templates
        missing = TILE_CODES - set(templates.labels)
        if missing and not excluded:
            warnings.warn(f"校准缺少牌面样本 · {', '.join(sorted(missing))}", stacklevel=2)
        self.meld_reader = MeldReader(templates)
        self.pool = ThreadPoolExecutor(max_workers=7)
        self.previous_round = None
        self.previous_wall = None
        self.hand_cache = None
        self.river_cache = {}
        self.score_cache = {}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.pool.shutdown(cancel_futures=True)
        self.meld_reader.__exit__(exc_type, exc, traceback)

    def reset(self):
        self.meld_reader.reset()
        self.previous_round = None
        self.previous_wall = None
        self.hand_cache = None
        self.river_cache.clear()
        self.score_cache.clear()

    def _read_hand_cached(self, image):
        crop = image.crop((190, 940, 1890, 1069))
        pixels = crop.tobytes()
        if self.hand_cache is not None:
            if self.hand_cache[0] == pixels:
                return deepcopy(self.hand_cache[2])
            arr = np.asarray(crop, dtype=np.int16)
            cached_hand = self.hand_cache[2]
            complete = (cached_hand.get("hand") and None not in cached_hand["hand"]
                        and (not cached_hand.get("drawn_slot") or cached_hand.get("drawn") is not None))
            if complete and same_crop_pixels(arr, self.hand_cache[1], tolerance=10):
                return deepcopy(cached_hand)
        else:
            arr = np.asarray(crop, dtype=np.int16)
        reading = read_hand(image, self.templates)
        self.hand_cache = (pixels, arr, reading)
        return deepcopy(reading)

    def read(self, image, name=None):
        pending_table = start_table_fields(
            image, self.numbers, self.winds, self.tesseract, self.pool, self.counters,
            score_cache=self.score_cache, previous_round=self.previous_round,
        )
        early_fields, early_round = pending_table[1], pending_table[4]
        meld_state = None
        hand_reading = None
        counts = None
        dora = None
        rivers = None

        if early_round is not None:
            # Overlap hand, river, and multiprocess meld reading with background Tesseract OCR.
            hand_reading = self._read_hand_cached(image)
            counts = infer_meld_counts(image, hand_reading["hand"], hand_reading["drawn_slot"])
            early_key = (early_round, early_fields.get("honba"), early_fields.get("dealer"))
            if None not in early_key and early_key != self.previous_round:
                self.meld_reader.reset()
                self.previous_round = early_key
                self.previous_wall = None
            meld_state = self.meld_reader.start_read(image, counts)
            dora = read_dora(image, self.templates)
            rivers = read_rivers(image, self.templates, self.river_cache)

        table = finish_table_fields(image, pending_table, self.tesseract, self.pool, score_cache=self.score_cache)
        scores = table["scores"].values()
        if table["round"] is None and sum(value is not None for value in scores) < 3:
            if meld_state is not None:
                self.meld_reader.finish_read(meld_state)
            return {"image": name, "status": "unavailable", **table}
        table["riichi_sticks_ocr"] = table["riichi_sticks"]
        missing_scores = [seat for seat, value in table["scores"].items() if value is None]
        if len(missing_scores) == 1 and table["riichi_sticks"] is not None:
            known_score = sum(score for score in scores if score is not None)
            inferred_score = 100000 - 1000 * table["riichi_sticks"] - known_score
            if -100000 < inferred_score <= 100000:
                table["scores"][missing_scores[0]] = inferred_score
        if None not in scores:
            unpaid = 100000 - sum(scores)
            if unpaid >= 0 and unpaid % 1000 == 0:
                table["riichi_sticks"] = unpaid // 1000
        result = {"image": name, "status": "visible", **table}
        if hand_reading is None:
            hand_reading = self._read_hand_cached(image)
        result.update(hand_reading)
        round_key = (table["round"], table["honba"], table["dealer"])
        if None not in round_key and round_key != self.previous_round:
            self.meld_reader.reset()
            self.previous_round = round_key
            self.previous_wall = None
            if meld_state is not None:
                self.meld_reader.finish_read(meld_state)
                meld_state = None
        if counts is None:
            counts = infer_meld_counts(image, result["hand"], result["drawn_slot"])
        result["meld_counts"] = counts
        if meld_state is None:
            meld_state = self.meld_reader.start_read(image, counts)
        result["rivers"] = rivers if rivers is not None else read_rivers(image, self.templates, self.river_cache)
        if not any(result["rivers"].values()) and result.get("remaining_tiles") in (69, 70):
            if self.previous_wall is not None and self.previous_wall < 60:
                self.meld_reader.reset()
                if meld_state is not None:
                    self.meld_reader.finish_read(meld_state)
                    meld_state = self.meld_reader.start_read(image, counts)
            self.previous_wall = None
        result["dora_indicators"] = dora if dora is not None else read_dora(image, self.templates)
        result["melds"] = self.meld_reader.finish_read(meld_state)
        enforce_unique_red_fives(result)
        result["closed_tile_counts"] = read_closed_counts(
            image, result["melds"], result["active_seat"], result["hand"], result["drawn_slot"]
        )
        # Validate wall-counter OCR against Mahjong wall conservation without overwriting upward on river occlusion.
        pop_wall, river_wall_mismatch = reconcile_wall_and_rivers(result, previous_wall=self.previous_wall)
        if pop_wall:
            self.score_cache.pop("wall", None)
        result["riichi"] = {seat: any(tile["riichi"] for tile in river)
                            for seat, river in result["rivers"].items()}
        result["riichi_stick_seats"] = visible_riichi_sticks(image) if table["riichi_sticks"] else []
        result["checks"] = consistency_checks(result)
        if river_wall_mismatch and "river_wall_mismatch" not in result["checks"]:
            result["checks"].append("river_wall_mismatch")
        if result["checks"]:
            result["status"] = "inconclusive"
        elif result.get("remaining_tiles") is not None:
            self.previous_wall = result["remaining_tiles"]
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--references", type=Path, default=ROOT / "profiles")
    parser.add_argument("--tesseract", default=shutil.which("tesseract"))
    parser.add_argument("--exclude-replay", action="append", metavar="IMAGE_NAME", default=[],
                        help="Exclude all training images from the same replay as this named reference")
    args = parser.parse_args()
    if not args.tesseract:
        parser.error("Install Tesseract or pass --tesseract.")
    excluded = set()
    if args.exclude_replay:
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
