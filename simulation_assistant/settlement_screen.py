"""Recognize the lower-right confirmation on four-player round results."""

import numpy as np
from PIL import Image

CONFIRM_REGION = (1580, 934, 1909, 1074)
LAYOUT_REGION = (192, 110, 1727, 830)
LAYOUT_SIZE = (12, 8)


def match_summary(image):
    # The final standings have a broad pink-red first-place banner.
    pixels = np.asarray(image.crop((750, 115, 1670, 355)), dtype=np.int16)
    red, green, blue = pixels.transpose(2, 0, 1)
    banner = (red >= 105) & (red - green >= 42) & (red - blue >= 35) & (blue >= green)
    return np.count_nonzero(banner.sum(axis=1) >= 245) >= 24


def detect_settlement(image):
    left, top, _, _ = CONFIRM_REGION
    pixels = np.asarray(image.crop(CONFIRM_REGION), dtype=np.int16)
    red, green, blue = pixels.transpose(2, 0, 1)
    background = (blue >= 58) & (blue - red >= 24) & (blue - green >= 10) & (green >= 31) & (red <= 119)
    caption = (red >= 145) & (green >= 87) & (red - green >= 19) & (green - blue >= 24)
    # The text can include a countdown, so look for the button border and the gold caption.
    for y, row in enumerate(background[:82]):
        edges = np.flatnonzero(np.diff(np.r_[False, row, False])).tolist()
        for start, end in zip(edges[::2], edges[1::2]):
            width = end - start
            if not (158 <= width <= 241 and 35 <= start <= 130 and 240 <= end <= 325):
                continue
            height = round(width * .36)
            if y + height > len(background):
                continue
            face = background[y:y + height, start:end]
            if (face[4:-4, :12].mean() < .8 or face[4:-4, -12:].mean() < .8
                    or face[-8:-3, 8:-8].mean() < .7):
                continue
            text = caption[y + 6:y + height - 5, start + width // 6:end - width // 8]
            rows, columns = np.nonzero(text)
            if (len(rows) < .07 * width * height or np.ptp(rows) < .33 * height
                    or np.ptp(columns) < .32 * width):
                continue
            if match_summary(image):
                return None
            layout = image.crop(LAYOUT_REGION).resize(LAYOUT_SIZE, Image.Resampling.BOX).tobytes()
            point = ((left + (start + end) / 2) / image.width, (top + y + height / 2) / image.height)
            return {"point": point, "layout": layout.hex()}
    return None
