"""Decode public melds from the four perspective-corrected strips."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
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
    guard_box: tuple | None = None
    guard_pixels: np.ndarray | None = None
    confirmed: bool = False


def tracked_regions(groups):
    boxes = []
    for kind, tiles in groups:
        for tile in tiles:
            boxes.append((tile.left, tile.bottom - tile.height, tile.right, tile.bottom))
            if kind == "pon" and tile.sideways:
                boxes.append((tile.left, tile.bottom - 2 * tile.height - 15,
                              tile.right, tile.bottom - tile.height + 5))
    return tuple(boxes)


def guard_region_for(strip, seat, reading):
    """Region immediately left of existing melds (or at right anchor) to detect new calls."""
    anchor, baseline, slope, nominal_width, _, normal_height = PROFILES[seat]
    baseline += STACK_MARGIN - 76
    if reading.regions:
        right = min(box[0] for box in reading.regions)
    else:
        right = anchor + 2
    left = max(0, right - round(nominal_width * 1.4))
    if right - left < 20:
        return None
    mid = (left + right) / 2
    bottom = min(strip.height, round(baseline + slope * (mid - 550)) + 4)
    top = max(0, bottom - normal_height - 4)
    return (left, top, right, bottom)


def region_pixels(strip, regions):
    return tuple(np.asarray(strip.crop(box), dtype=np.int16) for box in regions)


def same_tile_regions(strip, cached, *, check_guard=False):
    current = region_pixels(strip, cached.reading.regions)
    # Lighting in the live window shifts slightly even on unchanged tiles.
    # Compare against the last full read so that small changes cannot accumulate.
    if not all(np.max(np.abs(observed - original)) <= 14
               for observed, original in zip(current, cached.regions)):
        return False
    if check_guard and cached.guard_box is not None and cached.guard_pixels is not None:
        observed_guard = np.asarray(strip.crop(cached.guard_box), dtype=np.int16)
        if int(np.max(np.abs(observed_guard - cached.guard_pixels))) > 14:
            return False
    return True


def allowed_orientations(path):
    """Prune impossible tile orientations using Riichi Mahjong meld grammar (right-to-left)."""
    size = len(path)
    if size == 0:
        return (False, True)
    if size == 1:
        right = path[0]
        if right.code == "back" or right.sideways:
            return (False,)
        return (False, True)
    if size == 2:
        middle, right = path
        if right.code == "back":
            return (False,)
        if middle.code.removesuffix("r") == right.code.removesuffix("r"):
            return (False,) if (middle.sideways or right.sideways) else (False, True)
        # Two distinct suited tiles on the right can only complete a 3-tile chi with a sideways left tile.
        return (True,)
    if size == 3:
        left, middle, right = path
        if right.code == "back":
            return (False,)
        if left.code.removesuffix("r") == middle.code.removesuffix("r") == right.code.removesuffix("r"):
            return (False,) if any(tile.sideways for tile in path) else (True,)
        return ()
    return ()


def valid_meld_prefix(tile, path):
    """Check whether prepending `tile` to right-to-left `path` can still form a legal meld."""
    if tile.code.endswith("r") and any(item.code.endswith("r") for item in path):
        return False
    size = len(path)
    if size == 0:
        return True
    if size == 1:
        right = path[0]
        if right.code == "back":
            return not tile.sideways and tile.code != "back"
        if tile.code == "back":
            return False
        base_t, base_r = tile.code.removesuffix("r"), right.code.removesuffix("r")
        if right.sideways or tile.sideways or len(base_r) != 2:
            return base_t == base_r
        return len(base_t) == 2 and base_t[1] == base_r[1] and abs(int(base_t[0]) - int(base_r[0])) <= 2
    if size == 2:
        middle, right = path
        if right.code == "back":
            return not tile.sideways and tile.code != "back" and tile.code.removesuffix("r") == middle.code.removesuffix("r")
        if tile.code == "back":
            return False
        base_t = tile.code.removesuffix("r")
        base_m = middle.code.removesuffix("r")
        base_r = right.code.removesuffix("r")
        if base_m == base_r:
            return base_t == base_r
        if not tile.sideways or len(base_t) != 2 or base_t[1] != base_r[1]:
            return False
        first, mid, last = sorted((int(base_t[0]), int(base_m[0]), int(base_r[0])))
        return last - mid == mid - first == 1
    if size == 3:
        _, _, right = path
        if right.code == "back":
            return not tile.sideways and tile.code == "back"
        return tile.code != "back" and tile.code.removesuffix("r") == right.code.removesuffix("r")
    return False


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


def read_strip(strip, seat, templates, *, max_groups=4):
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
    def possible_backs(end):
        width = nominal_width + width_slope * (end - 550)
        height = round(normal_height)
        choices = []
        for width_delta in (0, -3, 3, -6, 6):
            left = end - round(width + width_delta)
            if left < 0:
                continue
            middle = (end + left) / 2
            for y_delta in (0, -4, 4):
                bottom = round(baseline + slope * (middle - 550)) + y_delta
                top = bottom - height
                if occupancy(pale_area, left, top, end, bottom) < .35 and occupancy(warm_area, left, top, end, bottom) > .45:
                    penalty = abs(width_delta) * .0008 + abs(y_delta) * .001
                    choices.append(Tile("back", left, end, bottom, height, .015 + penalty, False))
                    if y_delta == 0:
                        break
        retained = []
        for tile in sorted(choices, key=lambda tile: tile.cost):
            if all(abs(tile.left - seen.left) > 2 for seen in retained):
                retained.append(tile)
            if len(retained) == 4:
                break
        return retained

    @lru_cache(maxsize=None)
    def classify_box(left, top, right, bottom, sideways):
        raw = strip.crop((left, top, right, bottom))
        patch = raw.transpose(SIDEWAYS) if sideways else raw
        if tinted_area is not None and occupancy(tinted_area, left, top, right, bottom) >= .15:
            patch = balance_tile_light(patch, stride=4)
        feature = glyph(patch)
        code, distance, _ = classify(feature, templates)
        if code is None or distance > .070:
            return None
        return five_color(code, feature), distance

    @lru_cache(maxsize=None)
    def possible_tiles(end, sideways):
        width = (nominal_width + width_slope * (end - 550)) * (1.34 if sideways else 1)
        height = round(normal_height * (.73 if sideways else 1))
        choices = []
        best_cost = .20
        for width_delta in (0, -3, 3, -6, 6):
            left = end - round(width + width_delta)
            if left < 0:
                continue
            middle = (end + left) / 2
            base_bottom = round(baseline + slope * (middle - 550))
            for y_delta in (0, -4, 4):
                bottom = base_bottom + y_delta
                top = bottom - height
                face = occupancy(pale_area, left, top, end, bottom)
                penalty = abs(width_delta) * .0008 + abs(y_delta) * .001
                if face < .35 and not sideways:
                    if occupancy(warm_area, left, top, end, bottom) > .45:
                        choices.append(Tile("back", left, end, bottom, height, .015 + penalty, False))
                        if y_delta == 0:
                            break
                if face < .43:
                    continue
                if sideways:
                    above = occupancy(pale_area, left + 5, top - 15, end - 5, top - 4)
                    geo_penalty = penalty + max(0, above - .32) * .04
                else:
                    crown = occupancy(pale_area, left + 5, top + 2, end - 5, top + 13)
                    geo_penalty = penalty + max(0, .57 - crown) * .08
                if geo_penalty >= .070:
                    continue
                # Quantize crop coordinates to a 2px grid for cache sharing; glyph uses sigma=1.15 blur.
                result = classify_box(left & ~1, top & ~1, (end + 1) & ~1, (bottom + 1) & ~1, sideways)
                if result is None:
                    continue
                code, distance = result
                total_penalty = geo_penalty + (.05 if code == "P" and face < .75 else 0.)
                cost = distance + total_penalty
                choices.append(Tile(code, left, end, bottom, height, cost, sideways))
                if cost < best_cost:
                    best_cost = cost
                if y_delta == 0 and distance < .014:
                    break
            if width_delta == 0 and best_cost < .012:
                # A near-exact nominal match rarely needs ±6px width jitter.
                break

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
                need_closing_back = len(path) == 3 and path[-1].code == "back"
                orientations = allowed_orientations(path)
                for sideways in orientations:
                    tiles = possible_backs(end) if need_closing_back else possible_tiles(end, sideways)
                    for tile in tiles:
                        if not valid_meld_prefix(tile, path):
                            continue
                        score = cost + tile.cost
                        if score > .20:
                            continue
                        group = [tile, *path]
                        if len(group) >= 3 and (kind := meld_kind(group)):
                            legal.append((score, tile.left, kind, group))
                        if len(group) < 4 and allowed_orientations(group):
                            leading_tiles.append((score, tile.left, group))
            deduped = []
            seen = set()
            for item in sorted(leading_tiles, key=lambda item: item[0]):
                key = (tuple(t.code for t in item[2]), tuple(t.sideways for t in item[2]), item[1] // 3)
                if key not in seen:
                    seen.add(key)
                    deduped.append(item)
                    if len(deduped) == 10:
                        break
            frontier = deduped
            if not frontier:
                break
        return sorted(legal, key=lambda item: item[0] - .022 * len(item[3]))[:4]

    def weighted_cost(option, group_bonus=0.):
        cost, _, groups = option
        return cost - .022 * sum(len(tiles) for _, tiles in groups) - group_bonus * len(groups)

    frontier = [(0., anchor + delta, []) for delta in (-3, 0, 3)]
    options = [(0., anchor, [])]
    for _ in range(max_groups):
        onward = []
        for cost, cursor, groups in frontier:
            for score, left, kind, tiles in possible_groups(cursor):
                onward.append((cost + score, left, [(kind, tiles), *groups]))
        if not onward:
            break
        deduped_melds = []
        seen_melds = set()
        for item in sorted(onward, key=weighted_cost):
            key = (tuple((k, tuple(t.code for t in ts)) for k, ts in item[2]), item[1] // 4)
            if key not in seen_melds:
                seen_melds.add(key)
                deduped_melds.append(item)
                if len(deduped_melds) == 4:
                    break
        frontier = deduped_melds
        options.extend(frontier)

    _, _, groups = min(options, key=lambda option: weighted_cost(option, .034))
    # The screen packs melds from the corner inward, in order of calls.
    reading = [public_group(strip, seat, kind, tiles, templates) for kind, tiles in reversed(groups)]
    return StripReading(reading, tracked_regions(groups))


_worker_templates = None


def init_worker(templates):
    global _worker_templates
    _worker_templates = templates


def read_worker(strip, seat, max_groups=4):
    return read_strip(strip, seat, _worker_templates, max_groups=max_groups)


class MeldReader:
    """Skip empty seats and reuse confirmed melds while their tile regions match."""

    def __init__(self, templates):
        self.templates = templates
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

    def start_read(self, image, counts=None):
        pending = {}
        result = {}
        for seat, points in MELD_STRIPS.items():
            cached = self.cache.get(seat)
            expected = counts.get(seat) if counts is not None else None
            if expected == 0 and (cached is None or not cached.reading.groups or not cached.confirmed):
                result[seat] = []
                self.cache.pop(seat, None)
                continue

            strip = warp_meld_strip(image, points)
            pixels = strip.tobytes()
            if cached is not None:
                groups = cached.reading.groups
                count_matches = expected == len(groups)
                if (expected is None or count_matches) and cached.pixels == pixels:
                    if count_matches and not cached.confirmed:
                        cached.confirmed = True
                    result[seat] = groups
                    continue
                if count_matches and groups and same_tile_regions(strip, cached):
                    if not cached.confirmed:
                        cached.confirmed = True
                    result[seat] = groups
                    continue
                if expected is None and same_tile_regions(strip, cached, check_guard=True):
                    result[seat] = groups
                    continue
            limit = expected if isinstance(expected, int) and 0 < expected <= 4 else 4
            pending[seat] = (strip, pixels, expected, self.pool.submit(read_worker, strip, seat, limit))
        return result, pending

    def finish_read(self, state):
        result, pending = state
        for seat, (strip, pixels, expected, future) in pending.items():
            reading = future.result()
            cached = self.cache.get(seat)
            confirmed = expected is not None and len(reading.groups) == expected
            # Preserve confirmed melds across transient blur drops, but never let a provisional
            # (expected=None) animation hallucination lock out a subsequent count-confirmed reading.
            if (cached is not None and cached.confirmed
                    and len(reading.groups) < len(cached.reading.groups)
                    and not confirmed):
                result[seat] = cached.reading.groups
                continue
            result[seat] = reading.groups
            guard_box = guard_region_for(strip, seat, reading)
            guard_pixels = np.asarray(strip.crop(guard_box), dtype=np.int16) if guard_box is not None else None
            self.cache[seat] = CachedStrip(
                pixels, reading, region_pixels(strip, reading.regions), guard_box, guard_pixels, confirmed=confirmed
            )
        return {seat: result[seat] for seat in MELD_STRIPS}

    def read(self, image, counts=None):
        return self.finish_read(self.start_read(image, counts))
