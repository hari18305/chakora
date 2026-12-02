"""Keep FlightGear's window on screen.

A minimized FlightGear window still answers the property server and still writes screenshots
of the right size, but they are completely black. Fullscreen windows are also minimized by
Windows when they lose focus. Capture scripts call restore_window() before they start.
"""

from __future__ import annotations

import sys

SW_RESTORE = 9


def restore_window(title: str = "FlightGear") -> bool:
    """Un-minimize the window with this exact title and bring it to the front.

    Returns True if the window was found. Only implemented on Windows; elsewhere returns False.
    """
    if sys.platform != "win32":
        return False
    import ctypes

    user32 = ctypes.windll.user32
    hwnd = user32.FindWindowW(None, title)
    if not hwnd:
        return False
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, SW_RESTORE)
    user32.SetForegroundWindow(hwnd)
    return True


def is_minimized(title: str = "FlightGear") -> bool | None:
    """True or False for a found window; None if it was not found or this is not Windows."""
    if sys.platform != "win32":
        return None
    import ctypes

    user32 = ctypes.windll.user32
    hwnd = user32.FindWindowW(None, title)
    if not hwnd:
        return None
    return bool(user32.IsIconic(hwnd))
