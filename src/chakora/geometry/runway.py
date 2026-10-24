"""Runway geometry in the local ENU frame.

HAND-WRITTEN CORE: implement these yourself. Do not let AI fill them in.
"""

from __future__ import annotations

import numpy as np

from chakora.config import RunwayConfig


def runway_corners_enu(runway: RunwayConfig, use_displaced_threshold: bool = True) -> np.ndarray:
    """Four runway corners in ENU, with the origin at the landing threshold.

    Decide (and record in docs/geometry.md) whether the origin is the pavement
    end or the displaced threshold, and whether the far edge is the far pavement
    end or the far threshold. This must match what FlightGear actually paints.

    Inputs:
        runway: loaded config; runway.landing_end is the end being approached.
        use_displaced_threshold: if True, the near edge sits at the painted
            threshold rather than the pavement end.

    Returns:
        np.ndarray of shape (4, 3), metres, in this order:
            near-left, near-right, far-right, far-left
        where left and right are as seen by a pilot on final approach.
    """
    raise NotImplementedError("TODO(hand-written): runway_corners_enu")
