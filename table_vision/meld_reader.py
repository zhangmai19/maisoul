"""Decode public melds from the four perspective-corrected strips."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import multiprocessing

import numpy as np
from PIL import Image

from river_geometry import river_face_mask, tinted_face_mask
from tile_templates import balance_tile_light, classify, five_color, glyph
from meld_geometry import MELD_STRIPS, STACK_MARGIN, warp_meld_strip

SEATS = ("self", "right", "across", "left")
# Right anchor, main face baseline and width at x=550, their slopes, and face height.
PROFILES = {
    "self": (673, 145, 0, 56, .01, 66),
    "right": (661, 139, 0, 48, -.043, 68),
    "across": (671, 147, 0, 54, 0, 69),
    "left": (679, 110, .063, 55, 0, 71),
}
SIDEWAYS = Image.Transpose.ROTATE_270


@dataclass(frozen=True)
class Tile:
    code: str
    left: int
    right: int
    bottom: int
    height: int
    cost: float
    sideways: bool


@dataclass
class StripReading:
    groups: list
    regions: tuple


@dataclass
class CachedStrip:
    pixels: bytes
    reading: StripReading
    regions: tuple


def tracked_regions(groups):
    boxes = []
    for kind, tiles in groups:
        for tile in tiles:
            boxes.append((tile.left, tile.bottom - tile.height, tile.right, tile.bottom))
            if kind == "pon" and tile.sideways:
                boxes.append((tile.left, tile.bottom - 2 * tile.height - 15,
                              tile.right, tile.bottom - tile.height + 5))
    return tuple(boxes)


def region_pixels(strip, regions):
    return tuple(np.asarray(strip.crop(box), dtype=np.int16) for box in regions)


def same_tile_regions(strip, cached):
    current = region_pixels(strip, cached.reading.regions)
    # Lighting in the live window shifts slightly even on unchanged tiles.
    # Compare against the last full read so that small changes cannot accumulate.
    return all(np.max(np.abs(observed - original)) <= 14
               for observed, original in zip(current, cached.regions))


def meld_kind(tiles):
    sideways = [index for index, tile in enumerate(tiles) if tile.sideways]
    faces = [tile.code for tile in tiles]
    if sum(face.endswith("r") for face in faces) > 1:
        return None
    if len(faces) == 4 and faces[0] == faces[-1] == "back" and not sideways:
        if faces[1] != "back" and faces[1].removesuffix("r") == faces[2].removesuffix("r"):
            return "ankan"
    if len(sideways) != 1 or "back" in faces:
        return None
    bases = [face.removesuffix("r") for face in faces]
    if len(set(bases)) == 1:
        return "pon" if len(bases) == 3 else "daiminkan"
    if len(bases) == 3 and sideways == [0] and all(len(base) == 2 and base[1] == bases[0][-1] for base in bases):
        first, middle, last = sorted(int(face[0]) for face in bases)
        if last - middle == middle - first == 1:
            return "chi"
    return None


def stacked_face(strip, tile, templates, *, red_visible=False):
    for offset in (-15, -10, -5, 0, 5):
        bottom = tile.bottom - tile.height + offset
        raw = strip.crop((tile.left, bottom - tile.height, tile.right, bottom))
        if river_face_mask(np.asarray(raw, dtype=np.int16), minimum=100).mean() < .43:
            continue
        feature = glyph(balance_tile_light(raw.transpose(SIDEWAYS), stride=4))
        code, distance, margin = classify(feature, templates)
        if code is not None and code.removesuffix("r") == tile.code.removesuffix("r") and distance < .05 and margin > .001:
            code = five_color(code, feature)
            if not red_visible or not code.endswith("r"):
                return code
    return None


def public_group(strip, seat, kind, tiles, templates):
    faces = [tile.code for tile in tiles]
    if kind == "ankan":
        base = faces[1].removesuffix("r")
        # In four-player Mahjong Soul a quad of fives contains one red five.
        hidden = base + "r" if base[0] == "5" and base == faces[1] == faces[2] else base
        return {"type": kind, "tiles": [hidden, faces[1], faces[2], base]}

    called = next(index for index, tile in enumerate(tiles) if tile.sideways)
    relation = 3 if called == 0 else 1 if called == len(tiles) - 1 else 2
    origin = SEATS[(SEATS.index(seat) + relation) % 4]
    result = {"type": kind, "tiles": faces, "called": faces[called], "called_idx": called, "from": origin}
    if kind == "pon":
        added = stacked_face(strip, tiles[called], templates, red_visible=any(face.endswith("r") for face in faces))
        if added is not None:
            faces.insert(called + 1, added)
            result.update(type="kakan", added_idx=called + 1)
    return result


def read_strip(strip, seat, templates):
    anchor, baseline, slope, nominal_width, width_slope, normal_height = PROFILES[seat]
    baseline += STACK_MARGIN - 76
    rgb = np.asarray(strip, dtype=np.int16)
    red, green, blue = rgb.transpose(2, 0, 1)
    neutral = (rgb.min(axis=2) > 115) & (np.ptp(rgb, axis=2) < 32)
    tinted = tinted_face_mask(rgb)
    warm = (red > 125) & (red - green > 23) & (green - blue > 26)

    def integral(mask):
        return np.pad(mask, ((1, 0), (1, 0))).cumsum(0).cumsum(1)

    pale_area = integral(neutral | tinted)
    tinted_area = integral(tinted) if np.count_nonzero(tinted) >= 250 else None
    warm_area = integral(warm)
    image_width, image_height = strip.size

    def occupancy(area, left, top, right, bottom):
        x0, y0 = max(0, left), max(0, top)
        x1, y1 = min(image_width, right), min(image_height, bottom)
        if x1 <= x0 or y1 <= y0:
            return 0.
        pixels = area[y1, x1] - area[y0, x1] - area[y1, x0] + area[y0, x0]
        return float(pixels) / ((right - left) * (bottom - top))

    @lru_cache(maxsize=None)
    def possible_tiles(end, sideways):
        width = (nominal_width + width_slope * (end - 550)) * (1.34 if sideways else 1)
        height = round(normal_height * (.73 if sideways else 1))
        choices = []
        for width_delta, y_delta in product((-6, -3, 0, 3, 6), (-4, 0, 4)):
            left = end - round(width + width_delta)
            if left < 0:
                continue
            middle = (end + left) / 2
            bottom = round(baseline + slope * (middle - 550)) + y_delta
            top = bottom - height
            face = occupancy(pale_area, left, top, end, bottom)
            penalty = abs(width_delta) * .0008 + abs(y_delta) * .001
            if face < .35 and not sideways:
                if occupancy(warm_area, left, top, end, bottom) > .45:
                    choices.append(Tile("back", left, end, bottom, height, .015 + penalty, False))
            if face < .43:
                continue
            raw = strip.crop((left, top, end, bottom))
            patch = raw.transpose(SIDEWAYS) if sideways else raw
            if tinted_area is not None and occupancy(tinted_area, left, top, end, bottom) >= .15:
                patch = balance_tile_light(patch, stride=4)
            feature = glyph(patch)
            code, distance, _ = classify(feature, templates)
            if code is None or distance > .070:
                continue
            code = five_color(code, feature)
            if sideways:
                above = occupancy(pale_area, left + 5, top - 15, end - 5, top - 4)
                penalty += max(0, above - .32) * .04
            else:
                crown = occupancy(pale_area, left + 5, top + 2, end - 5, top + 13)
                penalty += max(0, .57 - crown) * .08
            if code == "P" and face < .75:
                penalty += .05
            choices.append(Tile(code, left, end, bottom, height, distance + penalty, sideways))

        retained = []
        for tile in sorted(choices, key=lambda tile: tile.cost):
            if all(tile.code != seen.code or abs(tile.left - seen.left) > 2 for seen in retained):
                retained.append(tile)
            if len(retained) == 4:
                break
        return retained

    @lru_cache(maxsize=None)
    def possible_groups(cursor):
        frontier = [(0., cursor, [])]
        legal = []
        for _ in range(4):
            leading_tiles = []
            for cost, end, path in frontier:
                orientations = (False,) if any(tile.sideways for tile in path) else (False, True)
                for sideways in orientations:
                    for tile in possible_tiles(end, sideways):
                        score = cost + tile.cost
                        if score > .20:
                            continue
                        group = [tile, *path]
                        leading_tiles.append((score, tile.left, group))
                        if len(group) >= 3 and (kind := meld_kind(group)):
                            legal.append((score, tile.left, kind, group))
            frontier = sorted(leading_tiles, key=lambda item: item[0])[:15]
        return sorted(legal, key=lambda item: item[0] - .022 * len(item[3]))[:5]

    def weighted_cost(option, group_bonus=0.):
        cost, _, groups = option
        return cost - .022 * sum(len(tiles) for _, tiles in groups) - group_bonus * len(groups)

    frontier = [(0., anchor + delta, []) for delta in (-2, 0, 2)]
    options = [(0., anchor, [])]
    for _ in range(4):
        onward = []
        for cost, cursor, groups in frontier:
            for score, left, kind, tiles in possible_groups(cursor):
                onward.append((cost + score, left, [(kind, tiles), *groups]))
        if not onward:
            break
        frontier = sorted(onward, key=weighted_cost)[:5]
        options.extend(frontier)

    _, _, groups = min(options, key=lambda option: weighted_cost(option, .034))
    # The screen packs melds from the corner inward, in order of calls.
    reading = [public_group(strip, seat, kind, tiles, templates) for kind, tiles in reversed(groups)]
    return StripReading(reading, tracked_regions(groups))


_worker_templates = None


def init_worker(templates):
    global _worker_templates
    _worker_templates = templates


def read_worker(strip, seat):
    return read_strip(strip, seat, _worker_templates)


class MeldReader:
    """Skip empty seats and reuse confirmed melds while their tile regions match."""

    def __init__(self, templates):
        self.cache = {}
        self.pool = ProcessPoolExecutor(
            max_workers=len(SEATS), mp_context=multiprocessing.get_context("spawn"),
            initializer=init_worker, initargs=(templates,),
        )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.pool.shutdown(cancel_futures=True)

    def reset(self):
        self.cache.clear()

    def read(self, image, counts=None):
        pending = {}
        result = {}
        for seat, points in MELD_STRIPS.items():
            cached = self.cache.get(seat)
            expected = counts.get(seat) if counts is not None else None
            if expected == 0 and (cached is None or not cached.reading.groups):
                result[seat] = []
                self.cache.pop(seat, None)
                continue

            strip = warp_meld_strip(image, points)
            pixels = strip.tobytes()
            if cached is not None:
                groups = cached.reading.groups
                count_matches = expected == len(groups)
                if (expected is None or count_matches) and cached.pixels == pixels:
                    result[seat] = groups
                    continue
                if count_matches and groups and same_tile_regions(strip, cached):
                    result[seat] = groups
                    continue
            pending[seat] = (strip, pixels, self.pool.submit(read_worker, strip, seat))

        for seat, (strip, pixels, future) in pending.items():
            reading = future.result()
            result[seat] = reading.groups
            self.cache[seat] = CachedStrip(pixels, reading, region_pixels(strip, reading.regions))
        return {seat: result[seat] for seat in MELD_STRIPS}
