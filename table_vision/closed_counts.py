"""Count visible tile backs on the three concealed opponent rails."""

import numpy as np

# Rails start at the end opposite the melds, so the shorter hands share these positions.
LEFT_POSITIONS = (108, 137, 168, 199, 232, 266, 302, 339, 377, 416, 458, 501, 546, 593, 642)
RIGHT_POSITIONS = (752, 695, 642, 594, 549, 505, 463, 423, 384, 347, 310, 275, 240, 206, 175)


def has_back(frame, x, y):
    x, y = round(x), round(y)
    patch = frame[y - 7:y + 8, x - 8:x + 9]
    if patch.size == 0:
        return False
    red, green, blue = patch.transpose(2, 0, 1)
    warm = (red > 115) & (green > 58) & (red - green > 14) & (green - blue > 18)
    return float(warm.mean()) >= .44


def rail_point(seat, index, *, separated=False):
    if seat == "across":
        return 1317 - 47.2 * index - (15 if separated else 0), 52
    positions = LEFT_POSITIONS if seat == "left" else RIGHT_POSITIONS
    y = positions[index]
    if separated:
        y += .48 * (positions[index + 1] - positions[index])
    if seat == "left":
        return 351 - .33 * (y - 90), y
    return 1602 + .325 * (y - 210), y


def infer_meld_counts(image, hand, drawn_slot):
    """Estimate the number of completed groups from the concealed tile rails."""
    counts = dict.fromkeys(("self", "right", "across", "left"))
    if hand is not None:
        size = len(hand) + bool(drawn_slot)
        if size in (1, 2, 4, 5, 7, 8, 10, 11, 13, 14):
            counts["self"] = (14 - size) // 3

    pixels = np.asarray(image, dtype=np.int16)
    for seat in ("right", "across", "left"):
        backs = [has_back(pixels, *rail_point(seat, slot)) for slot in range(13)]
        candidates = []
        for groups, size in enumerate((13, 10, 7, 4, 1)):
            minimum_visible = 13 if groups == 0 else max(1, size - 2)
            if not backs[size - 1] or sum(backs[:size]) < minimum_visible:
                continue
            # The next slot may contain a draw. Evidence farther down the rail
            # means the shorter hand is uncertain.
            if not any(backs[size + 1:]):
                candidates.append(groups)
        if len(candidates) == 1:
            counts[seat] = candidates[0]
    return counts


def read_closed_counts(image, melds, active_seat, hand, drawn_slot):
    pixels = np.asarray(image, dtype=np.int16)
    counts = {"self": None if hand is None else len(hand) + bool(drawn_slot)}
    for seat in ("right", "across", "left"):
        standing = 13 - 3 * len(melds[seat])
        if standing <= 0:
            counts[seat] = None
            continue
        matching = sum(has_back(pixels, *rail_point(seat, index)) for index in range(standing))
        # UI decorations occasionally cover parts of the rail. Require the gap-side standing tile.
        last_visible = has_back(pixels, *rail_point(seat, standing - 1))
        if not last_visible or matching < max(1, standing - 2):
            counts[seat] = None
            continue
        draw_visible = seat == active_seat and has_back(pixels, *rail_point(seat, standing, separated=True))
        counts[seat] = standing + draw_visible
    return counts
