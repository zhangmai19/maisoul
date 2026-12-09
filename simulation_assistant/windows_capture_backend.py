"""Capture a Win32 client area through the Windows compositor."""

import ctypes
from ctypes import wintypes
import threading

import psutil
import win32gui
import win32process
from windows_capture import WindowsCapture

_DWM = ctypes.WinDLL("dwmapi")
_USER = ctypes.WinDLL("user32")


def enable_dpi_awareness():
    setter = _USER.SetProcessDpiAwarenessContext
    setter.argtypes = (ctypes.c_void_p,)
    setter(ctypes.c_void_p(-4))  # Per-monitor v2, shared with the mouse coordinates.


def _snapshot_process_names():
    return {p.pid: p.info["name"] or "" for p in psutil.process_iter(["name"])}


def _dwm_attribute(hwnd, attribute, value):
    return _DWM.DwmGetWindowAttribute(wintypes.HWND(hwnd), attribute, ctypes.byref(value), ctypes.sizeof(value)) == 0


def _is_window_cloaked(hwnd):
    cloaked = wintypes.DWORD()
    return _dwm_attribute(hwnd, 14, cloaked) and bool(cloaked.value)


def client_crop(hwnd, frame):
    left, top, right, bottom = win32gui.GetClientRect(hwnd)
    width, height = right - left, bottom - top
    if width <= 0 or height <= 0:
        raise RuntimeError("The target window has no client area")
    frame_height, frame_width = frame.shape[:2]
    if (width, height) == (frame_width, frame_height):
        return frame
    x, y = win32gui.ClientToScreen(hwnd, (left, top))
    extended = wintypes.RECT()
    bounds = [win32gui.GetWindowRect(hwnd)]
    if _dwm_attribute(hwnd, 9, extended):
        bounds.insert(0, (extended.left, extended.top, extended.right, extended.bottom))
    for fx, fy, fr, fb in bounds:
        if abs(fr - fx - frame_width) > 2 or abs(fb - fy - frame_height) > 2:
            continue
        dx, dy = x - fx, y - fy
        if dx >= 0 and dy >= 0 and dx + width <= frame_width and dy + height <= frame_height:
            return frame[dy:dy + height, dx:dx + width]
    raise RuntimeError("The capture frame does not match the current window size")


class WindowCapture:
    def __init__(self, hwnd):
        self.latest = None
        self.ready = threading.Event()
        self.closed = threading.Event()
        self.capture = WindowsCapture(window_hwnd=hwnd, cursor_capture=False, minimum_update_interval=250)

        @self.capture.event
        def on_frame_arrived(frame, _control):
            self.latest = frame.frame_buffer[:, :, :3].copy()
            self.ready.set()

        @self.capture.event
        def on_closed():
            self.closed.set()
            self.ready.set()

        self.control = self.capture.start_free_threaded()

    def close(self):
        if not self.closed.is_set() and not self.control.is_finished():
            self.control.stop()

    def frame(self, hwnd):
        if not self.ready.wait(0.6) or self.closed.is_set() or self.latest is None:
            raise RuntimeError("No compositor frame is available")
        return client_crop(hwnd, self.latest)
