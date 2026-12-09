"""Capture the Mahjong Soul desktop client or Edge window through stdout."""

import argparse
from pathlib import Path
import sys
import time

from capture_protocol import HEADER


def packet(payload, stamp, hwnd=0):
    stream = sys.stdout.buffer
    stream.write(HEADER.pack(len(payload), stamp, hwnd))
    stream.write(payload)
    stream.flush()


def game_window(capture, previous):
    gui = capture.win32gui
    names = capture._snapshot_process_names()

    def eligible(hwnd):
        try:
            if not hwnd or not gui.IsWindowVisible(hwnd) or gui.IsIconic(hwnd):
                return False
            _, pid = capture.win32process.GetWindowThreadProcessId(hwnd)
            process = names.get(pid, "").casefold()
            title = gui.GetWindowText(hwnd).casefold()
            native = process in {"jantama_mahjongsoul.exe", "jantama_mahjongsoul"}
            browser = process in {"msedge.exe", "msedge"} and any(
                name in title for name in ("雀魂", "mahjong soul", "mahjongsoul", "jantama")
            )
            if not (native or browser) or capture._is_window_cloaked(hwnd):
                return False
            left, top, right, bottom = gui.GetClientRect(hwnd)
            return right - left >= 320 and bottom - top >= 200
        except gui.error:
            return False

    for hwnd in (gui.GetForegroundWindow(), previous):
        if eligible(hwnd):
            return hwnd

    if previous and gui.IsWindow(previous):
        return 0

    candidates = []

    def collect(hwnd, _):
        if eligible(hwnd):
            candidates.append(hwnd)
        return True

    gui.EnumWindows(collect, None)
    return candidates[0] if candidates else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=Path, nargs="+", help="Replay previously captured frames for a test")
    args = parser.parse_args()

    if args.frames:
        for path in args.frames:
            packet(path.read_bytes(), time.time_ns())
            time.sleep(1)
        return

    import cv2

    import windows_capture_backend as capture

    capture.enable_dpi_awareness()
    hwnd = 0
    session = None
    next_sample = time.monotonic()
    while True:
        time.sleep(max(0, next_sample - time.monotonic()))
        start = time.monotonic()
        stamp = time.time_ns()
        next_sample = start + 1
        try:
            target = game_window(capture, hwnd)
            if not target:
                packet(b"", stamp)
                continue
            if session is None or target != hwnd or session.closed.is_set() or session.control.is_finished():
                if session is not None:
                    session.close()
                session = None
                session = capture.WindowCapture(target)
            hwnd = target
            frame = session.frame(hwnd)
            ok, encoded = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            packet(encoded.tobytes() if ok else b"", stamp, hwnd)
        except (RuntimeError, capture.win32gui.error):
            packet(b"", stamp, hwnd)



if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        pass
