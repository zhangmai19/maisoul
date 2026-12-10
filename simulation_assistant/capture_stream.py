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


def _find_cdp_browser_hwnd(capture, page_title, previous):
    gui = capture.win32gui
    names = capture._snapshot_process_names()
    title_key = (page_title or "").casefold()
    terms = ("雀魂", "mahjong soul", "mahjongsoul", "jantama")

    def rank(hwnd):
        try:
            if not hwnd or not gui.IsWindowVisible(hwnd) or gui.IsIconic(hwnd) or capture._is_window_cloaked(hwnd):
                return None
            _, pid = capture.win32process.GetWindowThreadProcessId(hwnd)
            process = names.get(pid, "").casefold()
            if process not in {"msedge.exe", "msedge", "chrome.exe", "chrome"}:
                return None
            left, top, right, bottom = gui.GetClientRect(hwnd)
            if right - left < 320 or bottom - top < 200:
                return None
            wtitle = gui.GetWindowText(hwnd).casefold()
            if title_key and wtitle == title_key:
                return 0
            if title_key and wtitle.startswith(title_key):
                return 1
            if any(term in wtitle for term in terms):
                return 2
            return None
        except gui.error:
            return None

    if previous and rank(previous) is not None:
        return previous
    candidates = []

    def collect(hwnd, _):
        score = rank(hwnd)
        if score is not None:
            candidates.append((score, hwnd))
        return True

    gui.EnumWindows(collect, None)
    candidates.sort()
    return candidates[0][1] if candidates else 0


def _browser_content_rect(capture, hwnd):
    gui = capture.win32gui
    found = []

    def collect(child, _):
        try:
            if gui.IsWindowVisible(child) and gui.GetClassName(child) == "Chrome_RenderWidgetHostHWND":
                left, top, right, bottom = gui.GetClientRect(child)
                w, h = right - left, bottom - top
                if w >= 320 and h >= 200:
                    found.append((w * h, child, w, h))
        except gui.error:
            pass
        return True

    try:
        gui.EnumChildWindows(hwnd, collect, None)
        if not found:
            return None
        found.sort(reverse=True)
        _, child, w, h = found[0]
        px, py = gui.ClientToScreen(hwnd, (0, 0))
        cx, cy = gui.ClientToScreen(child, (0, 0))
        return (cx - px, cy - py, w, h)
    except gui.error:
        return None


def run_cdp_capture(port, host="127.0.0.1"):
    from cdp_client import (
        CdpError,
        CdpSession,
        capture_surface_png,
        crop_canvas_frame,
        discover_game_target,
        enable_background_focus,
        query_surface_metrics,
    )

    cv2 = None
    capture = None
    try:
        import cv2 as _cv2
        import windows_capture_backend as _capture

        _capture.enable_dpi_awareness()
        cv2 = _cv2
        capture = _capture
    except Exception:
        cv2 = None
        capture = None

    session = None
    target = None
    metrics = None
    last_discover = 0.0
    last_metrics = 0.0
    last_frame_shape = None
    browser_hwnd = 0
    wgc_session = None
    next_sample = time.monotonic()

    def close_wgc():
        nonlocal wgc_session, browser_hwnd, last_frame_shape
        if wgc_session is not None:
            try:
                wgc_session.close()
            except Exception:
                pass
            wgc_session = None
        browser_hwnd = 0
        last_frame_shape = None

    while True:
        time.sleep(max(0, next_sample - time.monotonic()))
        start = time.monotonic()
        next_sample = start + 1
        try:
            # Avoid blocking HTTP discovery on every 1s tick once connected; re-check every 5s.
            if session is None or target is None or start - last_discover >= 5.0:
                current = discover_game_target(port, host, timeout=1.0)
                last_discover = time.monotonic()
                if current is None:
                    if session is not None:
                        session.close()
                        session = None
                    close_wgc()
                    target = metrics = None
                    packet(b"", time.time_ns())
                    continue
                if session is None or target is None or current["ws_url"] != target["ws_url"]:
                    if session is not None:
                        session.close()
                    session = CdpSession(current["ws_url"])
                    enable_background_focus(session)
                    target = current
                    metrics = None
                    last_metrics = 0.0

            png = None
            stamp = None
            # Prefer passive Windows Graphics Capture (zero browser flicker, ~5ms, full GPU sharpness)
            # while keeping all clicks on CdpMouse in the background.
            if capture is not None and cv2 is not None:
                hwnd = _find_cdp_browser_hwnd(capture, target.get("title"), browser_hwnd)
                if hwnd:
                    try:
                        if (wgc_session is None or hwnd != browser_hwnd
                                or wgc_session.closed.is_set() or wgc_session.control.is_finished()):
                            close_wgc()
                            wgc_session = capture.WindowCapture(hwnd)
                            browser_hwnd = hwnd
                        frame = wgc_session.frame(hwnd)
                        stamp = time.time_ns()
                        shape = frame.shape[:2]
                        if metrics is None or shape != last_frame_shape or start - last_metrics >= 10.0:
                            metrics = query_surface_metrics(session)
                            last_metrics = time.monotonic()
                            last_frame_shape = shape
                        content_rect = _browser_content_rect(capture, hwnd)
                        cropped = crop_canvas_frame(frame, metrics, content_rect=content_rect)
                        ok, encoded = cv2.imencode(".png", cropped, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                        if ok:
                            png = encoded.tobytes()
                    except (RuntimeError, capture.win32gui.error):
                        close_wgc()
                else:
                    close_wgc()

            if png is None:
                if metrics is None or start - last_metrics >= 10.0:
                    metrics = query_surface_metrics(session)
                    last_metrics = time.monotonic()
                png = capture_surface_png(session, metrics)
                stamp = time.time_ns()
            packet(png, stamp, target["window_id"])
        except (CdpError, OSError, ValueError):
            if session is not None:
                session.close()
                session = None
            close_wgc()
            target = metrics = None
            last_discover = 0.0
            packet(b"", time.time_ns())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=Path, nargs="+", help="Replay previously captured frames for a test")
    parser.add_argument("--cdp-port", type=int, default=0, help="Capture Mahjong Soul Web via Chrome DevTools Protocol")
    parser.add_argument("--cdp-host", default="127.0.0.1", help="CDP debug host (default: 127.0.0.1)")
    args = parser.parse_args()

    if args.frames:
        for path in args.frames:
            packet(path.read_bytes(), time.time_ns())
            time.sleep(1)
        return

    if args.cdp_port > 0:
        run_cdp_capture(args.cdp_port, args.cdp_host)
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
