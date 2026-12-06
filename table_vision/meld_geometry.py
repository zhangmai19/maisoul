"""Meld-strip calibration for the four-player screenshot view."""

from PIL import Image
import numpy as np

from river_geometry import perspective_map, TILE_HEIGHT, TILE_WIDTH

STACK_MARGIN = 115

MELD_STRIPS = {
    "self": ((1372, 945), (1801, 945), (1829, 1038), (1379, 1038)),
    "right": ((1572, 250), (1501, 34), (1575, 34), (1641, 250)),
    "across": ((676, 75), (392, 75), (399, 33), (678, 33)),
    "left": ((196, 600), (117, 948), (29, 948), (122, 600)),
}


def warp_meld_strip(frame, points):
    base = perspective_map(points, 6 * TILE_WIDTH, TILE_HEIGHT)
    inverse = np.r_[base, 1].reshape(3, 3)
    offset = np.array(((1, 0, -6 * TILE_WIDTH), (0, 1, -STACK_MARGIN), (0, 0, 1)))
    translated = inverse @ offset
    translated /= translated[2, 2]
    return frame.transform(
        (12 * TILE_WIDTH + 18, STACK_MARGIN + TILE_HEIGHT + 8),
        Image.Transform.PERSPECTIVE,
        translated.ravel()[:8],
        Image.Resampling.BICUBIC,
    )
