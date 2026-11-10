"""Runway geometry in the local ENU frame.

Choices made here (to be checked against FlightGear's apt.dat in the spike):
  - The ENU origin is the painted (displaced) landing threshold, on the centreline.
  - The runway direction comes from the two published pavement-end coordinates,
    not from the published heading, which is rounded to a whole degree.
  - The far edge is the far PAVEMENT END. The far end's displaced threshold only
    applies to landings from that direction.
  - The side edges are the visible asphalt edges (RunwayConfig.label_width_m), which
    FlightGear draws about 1 m outside the nominal width on each side.
  - The runway is flat: every corner has z = 0. Both ends are published at the
    same elevation.
"""

from __future__ import annotations

import numpy as np

from chakora.config import RunwayConfig
from chakora.geometry.frames import geodetic_to_enu

UP = np.array([0.0, 0.0, 1.0])


def runway_axis_enu(runway: RunwayConfig) -> np.ndarray:
    """Unit horizontal vector along the runway in the landing direction."""
    near, far = runway.landing_end, runway.far_end
    to_far = geodetic_to_enu(
        far.latitude_deg, far.longitude_deg, far.elevation_m,
        near.latitude_deg, near.longitude_deg, near.elevation_m,
    )
    to_far[2] = 0.0
    return to_far / np.linalg.norm(to_far)


def runway_corners_enu(runway: RunwayConfig, use_displaced_threshold: bool = True) -> np.ndarray:
    """Four runway corners in ENU, with the origin at the landing threshold.

    The origin is always the displaced threshold, so the frame does not move
    with the flag; the flag only moves the near edge.

    Inputs:
        runway: loaded config; runway.landing_end is the end being approached.
        use_displaced_threshold: if True, the near edge sits at the painted
            threshold (the origin). If False, it sits at the pavement end,
            displaced_threshold_m before the origin.

    Returns:
        np.ndarray of shape (4, 3), metres, in this order:
            near-left, near-right, far-right, far-left
        where left and right are as seen by a pilot on final approach.
    """
    axis = runway_axis_enu(runway)
    left = np.cross(UP, axis)  # up x forward = left
    half_width = runway.label_width_m / 2.0
    displaced = runway.landing_end.displaced_threshold_m

    near_mid = np.zeros(3) if use_displaced_threshold else -displaced * axis
    far_mid = (runway.length_m - displaced) * axis

    return np.array([
        near_mid + half_width * left,
        near_mid - half_width * left,
        far_mid - half_width * left,
        far_mid + half_width * left,
    ])
