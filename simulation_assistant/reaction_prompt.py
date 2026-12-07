"""Recognize the action bar's Skip button in the calibrated Mahjong Soul view."""

import numpy as np

BUTTON_BOX = (1218, 773, 1382, 844)
ACTION_BAR = (1030, 742, 1580, 882)


def button_ink(image):
    pixels = np.asarray(image, dtype=np.int16)
    red, green, blue = pixels.transpose(2, 0, 1)
    return (red >= 138) & (green >= 125) & (blue >= 99) & (red - blue < 64) & (green - blue < 51)


def skip_reference(image):
    return button_ink(image.crop(BUTTON_BOX))


def has_reaction_prompt(image, reference):
    ink = button_ink(image.crop(ACTION_BAR))
    height, width = reference.shape
    reference_size = np.count_nonzero(reference)
    if not reference_size or not ink.any():
        return False
    overlap = np.fft.irfft2(np.fft.rfft2(ink) * np.fft.rfft2(reference, s=ink.shape, axes=(0, 1)).conj(),
                            s=ink.shape, axes=(0, 1))
    shared = overlap[:ink.shape[0]-height+1, :ink.shape[1]-width+1]
    integral = np.pad(ink.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
    window = integral[height:, width:] - integral[:-height, width:] - integral[height:, :-width] + integral[:-height, :-width]
    return bool(np.any(shared >= .58 * (window + reference_size - shared)))
