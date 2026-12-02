"""Grab the screen quickly, for flown capture.

FlightGear's own screenshot command takes about 2 s at 1920x1080. Grabbing the display takes
about 30 ms, which is what a 10 Hz frame rate needs. FlightGear must be fullscreen on the
grabbed monitor.
"""

from __future__ import annotations

import numpy as np


class ScreenGrabber:
    """Callable returning the monitor's current contents as a BGR uint8 array (height, width, 3)."""

    def __init__(self, monitor: int = 1):
        import mss  # imported here so the rest of the package does not need it

        self._sct = mss.MSS() if hasattr(mss, "MSS") else mss.mss()
        self._monitor = self._sct.monitors[monitor]

    @property
    def size(self) -> tuple[int, int]:
        """(width, height) of the grabbed monitor in pixels."""
        return self._monitor["width"], self._monitor["height"]

    def __call__(self) -> np.ndarray:
        shot = np.asarray(self._sct.grab(self._monitor))  # BGRA
        return np.ascontiguousarray(shot[:, :, :3])

    def close(self) -> None:
        self._sct.close()
