"""Read point totals and the remaining tile count from the calibrated 1920×1080 view."""

import argparse
from concurrent.futures import ThreadPoolExecutor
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
    buffer = io.BytesIO()
    digits.save(buffer, format="PNG")
    if alphabet is None:
        alphabet = "0123456789-" if signed else "0123456789"
    run = subprocess.run(
        [tesseract, "stdin", "stdout", "--psm", mode, "-c", f"tessedit_char_whitelist={alphabet}"],
        input=buffer.getvalue(), check=True, capture_output=True, timeout=10,
    )
    return run.stdout.decode("ascii").strip()


def recognize_digits(digits, tesseract, *, wall=False):
    label = ocr_digits(digits, tesseract, signed=not wall)
    if label is None:
        return None
    magnitude = label.removeprefix("-")
    if not magnitude.isdigit():
        return None
    value = int(label)
    if wall:
        return value if len(label) <= 2 and 0 <= value <= 70 else None
    return value if value % 100 == 0 and len(magnitude) <= 6 else None


def read_scoreboard(image, tesseract, pool):
    frame = image.convert("RGB")
    if abs(frame.width / frame.height - REFERENCE_SIZE[0] / REFERENCE_SIZE[1]) > 0.015:
        raise ValueError("Use a full game screenshot in the calibrated 16:9 layout.")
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
