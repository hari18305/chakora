"""Coordinate frame conversions.

HAND-WRITTEN CORE: implement these yourself. Do not let AI fill them in.

Conventions to fix in docs/geometry.md before implementing:
  - World: local ENU (x east, y north, z up), origin at the runway threshold.
  - Body: NED-style aircraft axes (x forward, y right wing, z down).
  - Camera: OpenCV axes (x right, y down, z forward along the optical axis).
  - Angles: roll, pitch, heading in degrees; heading is TRUE, clockwise from north.
"""

from __future__ import annotations

import numpy as np


def geodetic_to_enu(
    lat_deg: float,
    lon_deg: float,
    alt_m: float,
    ref_lat_deg: float,
    ref_lon_deg: float,
    ref_alt_m: float,
) -> np.ndarray:
    """Convert a geodetic point to local ENU coordinates about a reference point.

    Inputs:
        lat_deg, lon_deg, alt_m: the point (degrees, degrees, metres).
        ref_lat_deg, ref_lon_deg, ref_alt_m: the ENU origin, e.g. the runway threshold.
        Both altitudes must use the same reference (both MSL or both ellipsoidal).

    Returns:
        np.ndarray of shape (3,): [east, north, up] in metres.
    """
    raise NotImplementedError("TODO(hand-written): geodetic_to_enu")


def rotation_body_to_enu(roll_deg: float, pitch_deg: float, heading_deg: float) -> np.ndarray:
    """Rotation matrix taking body-frame vectors into the ENU world frame.

    Inputs:
        roll_deg: positive right wing down.
        pitch_deg: positive nose up.
        heading_deg: true heading, clockwise from north.

    Returns:
        np.ndarray of shape (3, 3): R_enu_body, so v_enu = R_enu_body @ v_body.
    """
    raise NotImplementedError("TODO(hand-written): rotation_body_to_enu")


def rotation_camera_to_body(
    cam_pitch_deg: float = 0.0,
    cam_yaw_deg: float = 0.0,
) -> np.ndarray:
    """Rotation matrix taking camera-frame vectors into the body frame.

    With zero mounting angles the optical axis (camera +z) points along body +x,
    camera +x along body +y (right wing) and camera +y along body +z (down).

    Inputs:
        cam_pitch_deg: camera tilt relative to the body x axis, positive up.
        cam_yaw_deg: camera pan relative to the body x axis, positive right.

    Returns:
        np.ndarray of shape (3, 3): R_body_cam, so v_body = R_body_cam @ v_cam.
    """
    raise NotImplementedError("TODO(hand-written): rotation_camera_to_body")
