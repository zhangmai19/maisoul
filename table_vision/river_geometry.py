"""Read rivers in the calibrated four-player view, using top-face geometry."""

from functools import lru_cache

import numpy as np
from PIL import Image

SIZE = (1919, 1079)
TILE_WIDTH = 56
TILE_HEIGHT = 76

# Each quadrilateral covers the top faces for six upright-width slots in the row.
# Corner order follows the player's view, starting at the first tile's inner corner.
ROWS = {
    "self": (
        ((774, 543), (1131, 543), (1137, 601), (767, 601)),
        ((767, 605), (1137, 605), (1144, 663), (761, 663)),
        ((761, 668), (1145, 668), (1153, 732), (754, 732)),
    ),
    "right": (
        ((1156, 527), (1135, 291), (1208, 291), (1236, 527)),
        ((1237, 527), (1211, 291), (1283, 291), (1316, 527)),
        ((1318, 527), (1286, 291), (1357, 291), (1395, 527)),
    ),
    "across": (
        ((1123, 285), (801, 285), (803, 240), (1120, 240)),
        ((1120, 240), (804, 240), (807, 197), (1117, 197)),
        ((1117, 196), (807, 196), (810, 153), (1114, 153)),
    ),
    "left": (
        ((775, 291), (751, 525), (674, 525), (704, 291)),
        ((702, 291), (672, 525), (595, 525), (634, 291)),
        ((630, 291), (592, 525), (515, 525), (561, 291)),
    ),
}


@lru_cache(maxsize=32)
def perspective_map(points, width, height, *, pad_left=0):
    source = ((pad_left, 0), (width + pad_left, 0), (width + pad_left, height), (pad_left, height))
    equations, rhs = [], []
    for (x, y), (px, py) in zip(source, points):
        equations.extend(((x, y, 1, 0, 0, 0, -px*x, -px*y), (0, 0, 0, x, y, 1, -py*x, -py*y)))
        rhs.extend((px, py))
    return np.linalg.solve(equations, rhs)


def warp_row(frame, points, count=6, *, pad_left=0):
    width = 6 * TILE_WIDTH
    return frame.transform(
        (count * TILE_WIDTH + pad_left, TILE_HEIGHT),
        Image.Transform.PERSPECTIVE,
        perspective_map(points, width, TILE_HEIGHT, pad_left=pad_left),
        Image.Resampling.BICUBIC,
    )


def upright_tile(row, start):
    return row.crop((start, 0, start + TILE_WIDTH, TILE_HEIGHT))


def face_fraction(tile):
    pixels = np.asarray(tile, dtype=np.int16)
    light = (pixels.min(axis=2) > 115) & (np.ptp(pixels, axis=2) < 32)
    return float(light.mean())


def tinted_face_mask(pixels):
    red, green, blue = pixels.transpose(2, 0, 1)
    return ((blue > 166) & (green > 126) & (red > 65) & (blue - red > 21)
            & (blue - red < 110) & (blue - green > 5) & (green - red > 10))


def river_face_mask(pixels, *, minimum=115):
    pale = (pixels.min(axis=2) > minimum) & (np.ptp(pixels, axis=2) < 32)
    return pale | tinted_face_mask(pixels)


def face_profile(row):
    pixels = np.asarray(row, dtype=np.int16)[7:TILE_HEIGHT - 7]
    return river_face_mask(pixels).mean(axis=0)


def tile_edge(profile, expected, radius, *, leading=False):
    """Find a narrow dark seam, including the edge at the end of an occupied row."""
    best_at, best_score = expected, .35
    for at in range(max(3, expected - radius), min(len(profile) - 3, expected + radius + 1)):
        if profile[at] > .38:
            continue
        left = profile[at - 3:at].mean()
        right = profile[at + 1:at + 4].mean()
        if leading and (left > .28 or right < .48):
            continue
        score = (right if leading else max(left, right)) - profile[at] - .021 * abs(at - expected)
        if score > best_score:
            best_at, best_score = at, score
    return best_at
