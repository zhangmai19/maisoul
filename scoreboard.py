"""Read point totals and the remaining tile count from the calibrated 1920×1080 view."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import io
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageOps

REFERENCE_SIZE = (1919, 1079)

# Calibrated on this four-player layout. Crop bounds are relative to REFERENCE_SIZE.
SCORE_REGIONS = {
    "self": ((910, 466, 1005, 495), 0),
    "right": ((1027, 385, 1063, 467), -90),
    "across": ((911, 350, 1004, 375), 180),
    "left": ((855, 387, 891, 472), 90),
}
WALL_REGION = (950, 427, 1002, 453)


def prepare_digits(frame, region, rotation, *, wall=False):
    pixels = np.asarray(frame.crop(region), dtype=np.int16)
    red, green, blue = pixels.transpose(2, 0, 1)
    if wall:
        foreground = (green > 80) & (green - red > 27) & (blue - red > 27)
    else:
        foreground = (red > 150) & (green > 100) & (red - green > 19) & (green - blue > 39)
    mask = Image.fromarray(np.where(foreground, 0, 255).astype(np.uint8))
    mask = mask.rotate(rotation, fillcolor=255, expand=True)
    bounds = ImageOps.invert(mask).getbbox()
    if bounds is None:
        return None
    trimmed = mask.crop(bounds)
    return ImageOps.expand(trimmed.resize((trimmed.width * 4, trimmed.height * 4)), border=20, fill=255)


def ocr_digits(digits, tesseract, *, signed=False, mode="7", alphabet=None):
    if digits is None:
        return None
    if alphabet is None:
        alphabet = "0123456789-" if signed else "0123456789"
    return recognize_mask(digits.mode, digits.size, digits.tobytes(), tesseract, mode, alphabet)


@lru_cache(maxsize=128)
def recognize_mask(image_mode, size, pixels, tesseract, mode, alphabet):
    buffer = io.BytesIO()
    Image.frombytes(image_mode, size, pixels).save(buffer, format="PNG")
    run = subprocess.run(
        [tesseract, "stdin", "stdout", "--psm", mode, "-c", f"tessedit_char_whitelist={alphabet}"],
        input=buffer.getvalue(), check=True, capture_output=True, timeout=10,
    )
    return run.stdout.decode("ascii").strip()


def recognize_digits(digits, tesseract, *, wall=False, mode="7"):
    label = ocr_digits(digits, tesseract, signed=not wall, mode=mode)
    if label is None:
        return None
    magnitude = label.removeprefix("-")
    if not magnitude.isdigit():
        return None
    value = int(label)
    if wall:
        return value if len(label) <= 2 and 0 <= value <= 70 else None
    return value if value % 100 == 0 and len(magnitude) <= 6 else None


def one_digit_error(observed, expected):
    if (observed < 0) != (expected < 0):
        return False
    shorter, longer = sorted((str(abs(observed)), str(abs(expected))), key=len)
    if len(shorter) == len(longer):
        return sum(a != b for a, b in zip(shorter, longer)) == 1
    return len(longer) == len(shorter) + 1 and any(
        shorter == longer[:index] + longer[index + 1:] for index in range(len(longer))
    )


def repair_point_total(image, scores, sticks, tesseract, pool):
    """Correct a single OCR digit only when the displayed ledger identifies it."""
    if sticks is None or any(value is None for value in scores.values()):
        return scores
    observed_sum = sum(scores.values())
    implied_pot = 100000 - observed_sum
    if implied_pot >= 0 and implied_pot % 1000 == 0:
        return scores
    difference = implied_pot - 1000 * sticks
    candidates = {seat: value + difference for seat, value in scores.items()
                  if abs(value + difference) <= 100000 and one_digit_error(value, value + difference)}
    if len(candidates) > 1:
        # Re-read ambiguous rows independently. Two different plausible
        # corrections must not turn into a fabricated score ledger.
        jobs = {seat: pool.submit(recognize_digits, prepare_digits(image, *SCORE_REGIONS[seat]),
                                  tesseract, mode="8") for seat in candidates}
        candidates = {seat: value for seat, value in candidates.items() if jobs[seat].result() == value}
    if len(candidates) == 1:
        return {**scores, **candidates}
    return scores


def read_scoreboard(image, tesseract, pool):
    frame = image if image.mode == "RGB" else image.convert("RGB")
    if abs(frame.width / frame.height - REFERENCE_SIZE[0] / REFERENCE_SIZE[1]) > 0.015:
        raise ValueError("Use a full game screenshot in the calibrated 16:9 layout.")
    if frame.size != REFERENCE_SIZE:
        frame = frame.resize(REFERENCE_SIZE, Image.Resampling.BILINEAR)
    futures = {
        seat: pool.submit(recognize_digits, prepare_digits(frame, region, rotation), tesseract)
        for seat, (region, rotation) in SCORE_REGIONS.items()
    }
    wall = pool.submit(recognize_digits, prepare_digits(frame, WALL_REGION, 0, wall=True), tesseract, wall=True)
    return {"scores": {seat: result.result() for seat, result in futures.items()}, "remaining_tiles": wall.result()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--tesseract", default=shutil.which("tesseract"))
    args = parser.parse_args()
    if args.tesseract is None:
        parser.error("Install Tesseract or pass --tesseract.")
    with ThreadPoolExecutor(max_workers=5) as pool:
        for path in args.images:
            with Image.open(path) as image:
                result = read_scoreboard(image, args.tesseract, pool)
            print(json.dumps({"image": path.name, **result}))


if __name__ == "__main__":
    main()
