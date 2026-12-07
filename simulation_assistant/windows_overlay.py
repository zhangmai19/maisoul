"""Configure the app's own Tk window for Windows capture and focus behavior."""

import ctypes
from ctypes import wintypes


def configure_overlay(root, *, accept_keyboard=False):
    root.update_idletasks()
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.GetAncestor.argtypes = (wintypes.HWND, wintypes.UINT)
    user32.GetAncestor.restype = wintypes.HWND
    top = user32.GetAncestor(root.winfo_id(), 2)  # GA_ROOT, the Tk wrapper window.
    if not top:
        return False

    user32.SetWindowDisplayAffinity.argtypes = (wintypes.HWND, wintypes.DWORD)
    user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
    user32.GetWindowDisplayAffinity.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
    user32.GetWindowDisplayAffinity.restype = wintypes.BOOL

    user32.GetWindowLongPtrW.argtypes = (wintypes.HWND, ctypes.c_int)
    user32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
    user32.SetWindowLongPtrW.argtypes = (wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t)
    user32.SetWindowLongPtrW.restype = ctypes.c_ssize_t
    user32.SetWindowPos.argtypes = (wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
                                   ctypes.c_int, ctypes.c_int, wintypes.UINT)
    user32.SetWindowPos.restype = wintypes.BOOL

    current = user32.GetWindowLongPtrW(top, -20)  # GWL_EXSTYLE
    no_activate = 0x08000000  # WS_EX_NOACTIVATE
    user32.SetWindowLongPtrW(top, -20, current & ~no_activate if accept_keyboard else current | no_activate)
    user32.SetWindowPos(top, wintypes.HWND(-1), 0, 0, 0, 0, 0x33)  # No move, resize or activate.
    affinity = wintypes.DWORD()
    return bool(user32.SetWindowDisplayAffinity(top, 0x11)
                and user32.GetWindowDisplayAffinity(top, ctypes.byref(affinity))
                and affinity.value == 0x11)
