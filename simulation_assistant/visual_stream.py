"""Read Windows capture packets from stdin and write public-frame JSON to stdout."""

import argparse
import io
import json
from pathlib import Path
import shutil
import struct
import sys

import numpy as np
from PIL import Image

from reaction_prompt import has_reaction_prompt, skip_reference

BASE = Path(__file__).resolve().parent.parent
HEADER = struct.Struct("<IQ")
MODE_BOX = (24, 186, 292, 227)


def banner(image):
    pixels = np.asarray(image.crop(MODE_BOX), dtype=np.int16)
    red, green, blue = pixels.transpose(2, 0, 1)
    return (red > 145) & (green > 83) & (green - blue > 25) & (red - blue > 48)


def is_bot_room(image, reference):
    observed = banner(image)
    # The four-player bot room label stays in this corner throughout play.
    for dy in (0, -1, 1, -2, 2):
        for dx in (0, -1, 1, -2, 2):
            shifted = np.roll(observed, (dy, dx), axis=(0, 1))
            shared = np.count_nonzero(reference & shifted)
            combined = np.count_nonzero(reference | shifted)
            if combined and shared / combined >= .75:
                return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=BASE)
    parser.add_argument("--references", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.root / "table_vision"))
    from table_reader import TableReader, normalize_frame, open_frame, read_calibration

    data = args.references or args.root
    config = read_calibration(data)
    reference_dir = "live-recognition-sample/edge-mgzk0xz7"
    known_room = banner(open_frame(data / config.get("room_reference", f"{reference_dir}/02.png")))
    skip_button = skip_reference(open_frame(data / config.get("reaction_reference", f"{reference_dir}/12.png")))
    tesseract = shutil.which("tesseract")
    if tesseract is None:
        raise RuntimeError("Tesseract was not found in WSL.")
    with TableReader(data, tesseract) as reader:
        while header := sys.stdin.buffer.read(HEADER.size):
            if len(header) != HEADER.size:
                raise EOFError("Incomplete capture header")
            length, captured = HEADER.unpack(header)
            if length == 0:
                response = {"status": "waiting", "message": "请打开雀魂网页端"}
            else:
                if length > 10 * 1024 * 1024:
                    raise ValueError("Capture packet is too large")
                data = sys.stdin.buffer.read(length)
                if len(data) != length:
                    raise EOFError("Incomplete capture image")
                try:
                    with Image.open(io.BytesIO(data)) as source:
                        frame = normalize_frame(source)
                    if is_bot_room(frame, known_room):
                        response = reader.read(frame)
                        response["reaction_prompt"] = has_reaction_prompt(frame, skip_button)
                    else:
                        response = {"status": "waiting", "message": "等待全屏的四人人机模拟"}
                except ValueError:
                    response = {"status": "waiting", "message": "等待全屏牌桌"}
            response["captured_ns"] = captured
            print(json.dumps(response, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
