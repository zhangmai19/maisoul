"""Recognize the action controls and selection rows in the calibrated view."""

from collections import Counter
from functools import lru_cache

import numpy as np
from PIL import Image

BUTTON_BOX = (1218, 773, 1382, 844)
CONTROL_AREA = (520, 596, 1510, 922)
ACTION_BAR = (1030, 742, 1580, 882)


def auto_win_switch(image):
    """Read the second glyph in the expanded live toolbar."""
    left, top = 14, 519
    red, green, blue = np.asarray(image.crop((left, top, 64, 829)), dtype=np.int16).transpose(2, 0, 1)
    arrow = (red[258:] > 175) & (green[258:] > 90) & (red[258:] - green[258:] > 25) & (green[258:] - blue[258:] > 40)
    if np.count_nonzero(arrow) < 150:
        return None

    on = (green > 115) & (green - red > 31) & (green - blue > 25)
    off = (blue > 125) & (green > 85) & (blue - red > 23) & (green - red > 10)
    ink = on | off
    rows = ((0, 55), (64, 122), (130, 188), (194, 250))
    if any(not 220 <= np.count_nonzero(ink[start:end]) <= 1500 for start, end in rows):
        return None
    start, end = rows[1]
    enabled, disabled = np.count_nonzero(on[start:end]), np.count_nonzero(off[start:end])
    if min(enabled, disabled) * 3 > max(enabled, disabled):
        return None
    return {"on": bool(enabled > disabled), "point": (40 / image.width, 613 / image.height)}


def button_ink(image):
    pixels = np.asarray(image, dtype=np.int16)
    red, green, blue = pixels.transpose(2, 0, 1)
    return (red >= 138) & (green >= 125) & (blue >= 99) & (red - blue < 64) & (green - blue < 51)


def skip_reference(image):
    return button_ink(image.crop(BUTTON_BOX))


@lru_cache(maxsize=16)
def _skip_reference_fft(shape, data, target_shape):
    reference = np.frombuffer(data, dtype=bool).reshape(shape)
    return np.fft.rfft2(reference, s=target_shape, axes=(0, 1)).conj(), int(np.count_nonzero(reference))


def find_skip(image, reference):
    ink = button_ink(image.crop(ACTION_BAR))
    height, width = reference.shape
    if not ink.any():
        return None
    ref_fft, reference_size = _skip_reference_fft(reference.shape, reference.astype(bool, copy=False).tobytes(), ink.shape)
    if not reference_size:
        return None
    overlap = np.fft.irfft2(np.fft.rfft2(ink) * ref_fft, s=ink.shape, axes=(0, 1))
    shared = overlap[:ink.shape[0] - height + 1, :ink.shape[1] - width + 1]
    integral = np.pad(ink.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
    window = integral[height:, width:] - integral[:-height, width:] - integral[height:, :-width] + integral[:-height, :-width]
    similarity = shared / np.maximum(window + reference_size - shared, 1)
    y, x = np.unravel_index(similarity.argmax(), similarity.shape)
    if similarity[y, x] < .58:
        return None
    return int(x) + ACTION_BAR[0] + 78, int(y) + ACTION_BAR[1] + 46


def button_colors(pixels):
    r, g, b = pixels.transpose(2, 0, 1)
    return {
        "chi": (g - r > 35) & (g - b > 11) & (g > 78),
        "pon": (b - g > 22) & (g - r > 38) & (b > 105),
        "reach": (r - g > 38) & (g - b > 19) & (r > 112),
        "kan": (r - g > 38) & (b - g > 31) & (r - b < 47) & (r > 90),
        "hora": (r > 95) & (r - g > 45) & (r - b > 45) & (g - b < 19),
    }


def visible_turn_clock(image):
    r, g, b = np.asarray(image.crop((1445, 749, 1757, 879)), dtype=np.int16).transpose(2, 0, 1)
    white = (r > 165) & (g > 165) & (b > 145) & (r - b < 40)
    gold = (r > 190) & (g > 115) & (r - g > 12) & (g - b > 45)
    ink = white | gold
    return bool(ink.sum() > 850 and np.count_nonzero(ink.sum(axis=1) > 8) >= 46)


def button_geometry(image):
    """Find the base and lettering of actual controls without relying on the Skip caption."""
    if not visible_turn_clock(image):
        return {}
    left, top, right, bottom = CONTROL_AREA
    area = np.asarray(image.crop(CONTROL_AREA), dtype=np.int16)
    r, g, b = area.transpose(2, 0, 1)
    sum3 = r + g + b
    neutral = (np.ptp(area, axis=2) < 27) & (sum3 >= 165) & (sum3 <= 405)
    light = ((r >= 142) & (g >= 123) & (b >= 92)) | ((g > 161) & (g - r > 16)) | ((r > 165) & (b > 137))

    def integral(mask):
        return np.pad(mask.cumsum(axis=0, dtype=np.int32).cumsum(axis=1, dtype=np.int32), ((1, 0), (1, 0)))

    bright = integral(light)
    shapes = {kind: integral(mask) for kind, mask in {**button_colors(area), "none": neutral}.items()}
    best = {}
    yy, xx = np.meshgrid(np.arange(662, 867, 4) - top, np.arange(624, 1381, 6) - left, indexing="ij")
    for scale in (.77, .88, 1., 1.12):

        def density(table, offsets):
            x0, y0, x1, y1 = (round(scale * value) for value in offsets)
            x_start, x_end = (np.clip(xx + item, 0, right - left) for item in (x0, x1))
            y_start, y_end = (np.clip(yy + item, 0, bottom - top) for item in (y0, y1))
            return (table[y_end, x_end] - table[y_start, x_end] -
                    table[y_end, x_start] + table[y_start, x_start]) / ((x1 - x0) * (y1 - y0))

        caption = density(bright, (-57, -40, 57, 29))
        for kind, table in shapes.items():
            base = density(table, (-65, 32, 88, 46))
            shoulder = density(table, (44, -4, 86, 33))
            outside = density(table, (-65, 53, 88, 64))
            above = density(table, (44, -51, 86, -34))
            match = (caption >= .095) & (base >= .45) & (shoulder >= .28) & (base >= outside + .19) & (shoulder >= above + .10)
            if kind == "none":
                match &= (xx + left >= 1080) & (yy + top >= 755)
            score = np.where(match, .65 * base + .4 * shoulder + caption - .4 * outside, 0)
            index = np.unravel_index(score.argmax(), score.shape)
            value = float(score[index])
            if value > (best[kind][0] if kind in best else .58):
                best[kind] = (value, (int(xx[index]) + left, int(yy[index]) + top + 5))

    if "none" in best:
        skip_y = best["none"][1][1]
        # A colored patch on the table can resemble a control. It must line up
        # with Skip's row or with the row of extra controls above it.
        best = {kind: result for kind, result in best.items()
                if abs(skip_y - result[1][1]) <= 33 or 88 <= skip_y - result[1][1] <= 145}
    ranked = sorted(((value, kind, point) for kind, (value, point) in best.items()), reverse=True)
    buttons = {}
    for _, kind, point in ranked:
        if any(abs(point[0] - px) < 135 and abs(point[1] - py) < 64 for px, py in buttons.values()):
            continue
        buttons[kind] = point
    if "none" not in buttons or not buttons.keys() - {"none"}:
        return {}
    return {kind: (px / image.width, py / image.height) for kind, (px, py) in buttons.items()}


def action_buttons(image, references):
    anchor = next((point for reference in references if (point := find_skip(image, reference))), None)
    if anchor is None:
        return button_geometry(image)
    x, y = anchor
    buttons = [("none", anchor)]
    for row, column in ((0, 1), (0, 2), (1, 0), (1, 1), (1, 2)):
        cx, cy = x - 285 * column, y - 129 * row
        area = np.asarray(image.crop((cx - 90, cy - 62, cx + 123, cy + 44)), dtype=np.int16)
        bright = (area.max(axis=2) > 165) & (area.min(axis=2) > 86)
        if bright[15:85, 28:189].mean() < .11:
            continue
        fits = []
        for kind, mask in button_colors(area).items():
            for offset in (-18, 0, 18, 36):
                body = mask[57:102, 122 + offset:168 + offset].mean()
                above = mask[:18, 122 + offset:168 + offset].mean()
                if body >= .25 and body >= above + .12:
                    fits.append((body, kind, offset))
        if fits:
            _, kind, offset = max(fits)
            buttons.append((kind, (cx + offset, cy + 5)))
    counts = Counter(kind for kind, _ in buttons)
    result = {kind: (px / image.width, py / image.height) for kind, (px, py) in buttons if counts[kind] == 1}
    if set(result) <= {"none"} or any(count > 1 for count in counts.values()):
        geom = button_geometry(image)
        if geom:
            return geom
    return result


def win_caption(image, point):
    x, y = round(point[0] * image.width), round(point[1] * image.height)
    pixels = np.asarray(image.crop((x - 90, y - 62, x + 90, y + 22)), dtype=np.int16)
    r, g, b = pixels.transpose(2, 0, 1)
    ink = (r >= 178) & (g >= 106) & (r - b >= 38) & (g - b >= 25)
    rows, columns = np.where(ink)
    if len(rows) < 180 or np.ptp(rows) < 21 or np.ptp(columns) < 31:
        return None
    trimmed = ink[rows.min():rows.max() + 1, columns.min():columns.max() + 1]
    return np.asarray(Image.fromarray(trimmed).resize((72, 44), Image.Resampling.NEAREST), dtype=bool)


def confirmed_win_button(image, buttons, references):
    point = buttons.get("hora")
    if not point:
        return False
    caption = win_caption(image, point)
    return caption is not None and any(
        np.count_nonzero(caption & reference) / np.count_nonzero(caption | reference) >= .68
        for reference in references
    )


def bank_clock_visible(image):
    r, g, b = np.asarray(image.crop((1450, 744, 1730, 878)), dtype=np.int16).transpose(2, 0, 1)
    white = (r > 165) & (g > 165) & (b > 145) & (r - b < 40)
    gold = (r > 190) & (g > 115) & (r - g > 12) & (g - b > 45)
    return bool(white.sum() < 240 and gold.sum() > 1200 and np.count_nonzero(gold.sum(axis=1) > 7) > 48)


def choice_panel_bounds(image):
    """Locate the meld picker's frame; its width depends on the displayed choices."""
    r, g, b = np.asarray(image.crop((782, 505, 1136, 755)), dtype=np.int16).transpose(2, 0, 1)
    title = (r >= 40) & (r < 149) & (r - g >= 16) & (r - b >= 6) & (g < 82)
    lines = np.flatnonzero(title.mean(axis=1) >= .52)
    bands = [part for part in np.split(lines, np.flatnonzero(np.diff(lines) > 5) + 1) if len(part) >= 18]
    if not bands:
        return None

    left, top = 215, 774
    r, g, b = np.asarray(image.crop((left, top, 1705, 918)), dtype=np.int16).transpose(2, 0, 1)
    gold = (r >= 130) & (r - g >= 26) & (g - b >= 23)
    best = ()
    for line in np.flatnonzero(gold.sum(axis=1) >= 240):
        y = int(line) + top
        header = next((int(band[-1]) + 505 for band in reversed(bands)
                       if 116 <= y - (int(band[-1]) + 505) <= 330), None)
        if header is None:
            continue
        lit = np.flatnonzero(gold[line])
        for run in np.split(lit, np.flatnonzero(np.diff(lit) > 13) + 1):
            low, high = int(run[0]) + left, int(run[-1]) + left
            if len(run) >= 240 and low < image.width / 2 < high and abs((low + high - image.width) / 2) < 115:
                candidate = (len(run), low, header, high, y)
                if candidate > best:
                    best = candidate
    if not best:
        return None
    _, low, header, high, y = best
    return max(0, low - 9), header + 6, min(image.width, high + 10), y - 10


def has_choice_panel(image):
    return choice_panel_bounds(image) is not None


def hand_brightness(image, boxes):
    return tuple(float(np.percentile(np.asarray(image.crop(box)).min(axis=2), 85)) for box in boxes)


def highlighted_reach_slots(image, cards, boxes, classify_face, *, baseline=()):
    if not cards or len(cards) != len(boxes):
        return []
    faces = hand_brightness(image, boxes)
    brightest = max(faces)
    if brightest < 128 or brightest - min(faces) < 25:
        return []
    # Compare against each tile before the menu opened, so a slightly dimmer
    # legal tile isn't discarded just because another legal tile is brighter.
    levels = tuple(max(128, level - 27) for level in baseline) if len(baseline) == len(faces) else (
        max(128, brightest - 24),) * len(faces)
    slots = []
    for index, (code, value, threshold) in enumerate(zip(cards, faces, levels)):
        if not code or value < threshold:
            continue
        left, top, right, bottom = boxes[index]
        if any(classify_face(image.crop((left, top - up, right, bottom - up))) == code for up in (0, 14, 28, 42)):
            slots.append(index)
    return slots


def visible_choice_groups(image, classify_face, bounds=None):
    """Read the selectable groups from tile spacing inside the recognized menu."""
    bounds = bounds or choice_panel_bounds(image)
    if bounds is None:
        return []
    left, top, _, _ = bounds
    pixels = np.asarray(image.crop(bounds), dtype=np.int16)
    r, g, b = pixels.transpose(2, 0, 1)
    face = (pixels.min(axis=2) >= 145) & (np.ptp(pixels, axis=2) < 33)
    backing = (r >= 135) & (r - g >= 27) & (g - b >= 22)
    ink = ((g >= 67) & (g - r > 34) & (g - b > 18)) | ((r >= 90) & (r - g > 55) & (r - b > 49))
    panel = face | ink | backing
    groups = {}
    classified = {}
    for y in range(30, face.shape[0] - 29, 8):
        across = panel[y - 28:y + 28].mean(axis=0) > .21
        edges = np.flatnonzero(np.diff(np.r_[False, across, False])).tolist()
        tiles = []
        for start, end in zip(edges[::2], edges[1::2]):
            width = end - start
            if not 36 <= width <= 111:
                continue
            occupied = np.flatnonzero(panel[:, start + 3:end - 3].mean(axis=1) > .18)
            splits = np.split(occupied, np.flatnonzero(np.diff(occupied) > 7) + 1)
            strip = next((item for item in splits if item.size and item[0] <= y <= item[-1]), None)
            if strip is None:
                continue
            y0, y1 = int(strip[0]), int(strip[-1]) + 1
            if not 1.05 * width <= y1 - y0 <= 1.85 * width:
                continue
            paper = face[y0:y1, start:end].mean()
            orange = backing[y0:y1, start:end].mean()
            box = (left + start, top + y0, left + end, top + y1)
            if box not in classified:
                trim = max(4, round((y1 - y0) * .055))
                crop = image.crop((box[0], box[1] + trim, box[2], box[3]))
                classified[box] = "?" if orange >= .48 and paper < .28 else classify_face(crop)
            tiles.append((box, classified[box]))
        runs = []
        for box, tile in tiles:
            if not runs:
                runs.append([])
            if runs[-1]:
                prior = runs[-1][-1][0]
                gap = box[0] - prior[2]
                shorter_width = min(box[2] - box[0], prior[2] - prior[0])
                if gap > max(8, shorter_width * .20):
                    runs.append([])
            runs[-1].append((box, tile))
        for run in runs:
            if not 1 <= len(run) <= 4 or any(tile is None for _, tile in run):
                continue
            if max(box[1] for box, _ in run) - min(box[1] for box, _ in run) > 12:
                continue
            visible = [box for box, tile in run if tile != "?"]
            if not visible:
                continue
            # Individual faces are safe targets even if the gap in the middle of the group isn't clickable.
            hit = visible[(len(visible) - 1) // 2]
            labels = tuple(sorted(tile for _, tile in run))
            x, y_hit = (hit[0] + hit[2]) / 2, (hit[1] + hit[3]) / 2
            near = next((key for key in groups if abs(key[0] - x) <= 12 and abs(key[1] - y_hit) <= 20
                         and key[2] == labels), None)
            groups[near or (x, y_hit, labels)] = (labels, (x / image.width, y_hit / image.height))
    return list(groups.values())
