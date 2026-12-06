"""Capture only the user's Edge Mahjong Soul window and send frames through stdout."""

import argparse
from pathlib import Path
import struct
import sys
import time

import cv2

HEADER = struct.Struct("<IQ")


def packet(payload, stamp):
    stream = sys.stdout.buffer
    stream.write(HEADER.pack(len(payload), stamp))
    stream.write(payload)
    stream.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture-root", type=Path, required=True)
    parser.add_argument("--frames", type=Path, nargs="+", help="Replay previously captured frames for a test")
    args = parser.parse_args()

    if args.frames:
        for path in args.frames:
            packet(path.read_bytes(), time.time_ns())
            time.sleep(1)
        return

    sys.path.insert(0, str(args.capture_root))
    from mahjongsoul_advisor import find_mahjong_window, capture_window_client_bgr

    next_sample = time.monotonic()
    while True:
        time.sleep(max(0, next_sample - time.monotonic()))
        start = time.monotonic()
        stamp = time.time_ns()
        next_sample = start + 1
        try:
            hwnd, title, process = find_mahjong_window("雀魂")
            if process.casefold() not in {"msedge.exe", "msedge"} or "雀魂" not in title:
                packet(b"", stamp)
                continue
            frame = capture_window_client_bgr(hwnd, avoid_glare=False)
            ok, encoded = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            packet(encoded.tobytes() if ok else b"", stamp)
        except RuntimeError:
            packet(b"", stamp)


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        pass
