"""Move and click on the foreground Windows game client."""

import ctypes
from ctypes import wintypes
import time


class MouseInput(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", wintypes.WPARAM)]


class Input(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("mouse", MouseInput)]


class WindowsMouse:
    def __init__(self):
        self.api = ctypes.WinDLL("user32", use_last_error=True)
        self.rect_issue = None
        api = self.api
        api.GetForegroundWindow.restype = wintypes.HWND
        api.GetClientRect.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.RECT))
        api.ClientToScreen.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.POINT))
        api.GetClassNameW.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
        api.GetWindowTextW.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
        api.GetCursorPos.argtypes = (ctypes.POINTER(wintypes.POINT),)
        api.SetCursorPos.argtypes = (ctypes.c_int, ctypes.c_int)
        api.GetAsyncKeyState.argtypes = (ctypes.c_int,)
        api.GetAsyncKeyState.restype = ctypes.c_short
        api.WindowFromPoint.argtypes = (wintypes.POINT,)
        api.WindowFromPoint.restype = wintypes.HWND
        api.GetAncestor.argtypes = (wintypes.HWND, wintypes.UINT)
        api.GetAncestor.restype = wintypes.HWND
        api.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(Input), ctypes.c_int)
        api.SendInput.restype = wintypes.UINT
        # WGC uses physical pixels. Match the worker thread's coordinate space to the capture.
        dpi = api.SetThreadDpiAwarenessContext
        dpi.argtypes = (ctypes.c_void_p,)
        dpi.restype = ctypes.c_void_p
        if not dpi(ctypes.c_void_p(-4)):
            raise OSError("无法切换到物理像素坐标")

    def escape_pressed(self):
        return bool(self.api.GetAsyncKeyState(0x1B) & 0x8000)

    def client_rect(self, window, frame_size):
        self.rect_issue = None
        if self.api.GetForegroundWindow() != window:
            self.rect_issue = "雀魂窗口不在前台"
            return None
        window_class = ctypes.create_unicode_buffer(128)
        self.api.GetClassNameW(window, window_class, len(window_class))
        if window_class.value.startswith("Chrome_WidgetWin"):
            title = ctypes.create_unicode_buffer(256)
            self.api.GetWindowTextW(window, title, len(title))
            if not any(term in title.value.casefold() for term in ("雀魂", "mahjong soul", "mahjongsoul", "jantama")):
                self.rect_issue = "浏览器当前标签页不是雀魂"
                return None
        rect, origin = wintypes.RECT(), wintypes.POINT()
        if not self.api.GetClientRect(window, ctypes.byref(rect)) or not self.api.ClientToScreen(window, ctypes.byref(origin)):
            self.rect_issue = "无法获取雀魂客户区"
            return None
        size = (rect.right - rect.left, rect.bottom - rect.top)
        if size != frame_size:
            self.rect_issue = f"采集尺寸 {frame_size[0]}×{frame_size[1]} 与客户区 {size[0]}×{size[1]} 不同"
            return None
        return origin.x, origin.y, *size

    def can_click(self, window, point):
        if any(self.api.GetAsyncKeyState(button) & 0x8000 for button in (1, 2, 4)):
            return False
        hit = self.api.WindowFromPoint(wintypes.POINT(*point))
        return bool(hit and self.api.GetAncestor(hit, 2) == window)

    def cursor(self):
        point = wintypes.POINT()
        if not self.api.GetCursorPos(ctypes.byref(point)):
            raise OSError("无法读取鼠标位置")
        return point.x, point.y

    def move(self, point):
        return bool(self.api.SetCursorPos(*point)) and self.cursor() == point

    def click(self):
        down = Input(0, MouseInput(dwFlags=0x0002))
        up = Input(0, MouseInput(dwFlags=0x0004))
        size = ctypes.sizeof(Input)
        send = self.api.SendInput
        if send(1, ctypes.byref(down), size) != 1:
            return False
        try:
            # Give the client a frame to observe the button press before release.
            time.sleep(.055)
        finally:
            released = send(1, ctypes.byref(up), size) == 1 or send(1, ctypes.byref(up), size) == 1
        return released
