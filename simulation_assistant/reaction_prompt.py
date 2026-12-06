"""Recognize the action bar's Skip button in the calibrated Mahjong Soul view."""

import numpy as np

BUTTON_BOX = (1218, 773, 1382, 844)


def button_ink(image):
    pixels = np.asarray(image, dtype=np.int16)
    red, green, blue = pixels.transpose(2, 0, 1)
    return (red >= 138) & (green >= 125) & (blue >= 99) & (red - blue < 64) & (green - blue < 51)


def skip_reference(image):
    return button_ink(image.crop(BUTTON_BOX))


def has_reaction_prompt(image, reference):
    left, top, right, bottom = BUTTON_BOX
    pad_x, pad_y = 20, 8
    ink = button_ink(image.crop((left-pad_x, top-pad_y, right+pad_x, bottom+pad_y)))
    height, width = reference.shape
    for offset_y in (0, -2, 2, -5, 5, -8, 8):
        y = pad_y + offset_y
        for offset_x in (0, -2, 2, -5, 5, -9, 9, -15, 15, -20, 20):
            x = pad_x + offset_x
            candidate = ink[y:y+height, x:x+width]
            shared = np.count_nonzero(reference & candidate)
            combined = np.count_nonzero(reference | candidate)
            if combined and shared / combined >= .58:
                return True
    return False
