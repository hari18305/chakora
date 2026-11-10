"""Coordinate frame conversions.

Conventions:
  - World: local ENU (x east, y north, z up), origin at the runway threshold.
  - Body: NED-style aircraft axes (x forward, y right wing, z down).
  - Camera: OpenCV axes (x right, y down, z forward along the optical axis).
  - Angles: roll, pitch, heading in degrees; heading is TRUE, clockwise from north.
"""

from __future__ import annotations

import numpy as np

# WGS84 ellipsoid.
WGS84_A = 6378137.0  # semi-major axis, metres
WGS84_F = 1.0 / 298.257223563  # flattening
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)  # first eccentricity squared

# A level aircraft heading north has body x = north, y = east, z = down.
# Columns are those body axes written in ENU.
R_ENU_NED = np.array([
    [0.0, 1.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 0.0, -1.0],
])

# With no mounting angles: camera z (optical axis) = body x, camera x = body y,
# camera y = body z. Columns are the camera axes written in body axes.
R_BODY_CAM_ZERO = np.array([
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
])


def _rot_x(angle_rad: float) -> np.ndarray:
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _rot_y(angle_rad: float) -> np.ndarray:
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rot_z(angle_rad: float) -> np.ndarray:
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def geodetic_to_ecef(lat_deg: float, lon_deg: float, alt_m: float) -> np.ndarray:
    """Geodetic (WGS84) to Earth-centred Earth-fixed coordinates, metres."""
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    sin_lat, cos_lat = np.sin(lat), np.cos(lat)
    # Prime-vertical radius of curvature: distance from the surface to the polar
    # axis along the ellipsoid normal.
    n = WGS84_A / np.sqrt(1.0 - WGS84_E2 * sin_lat**2)
    return np.array([
        (n + alt_m) * cos_lat * np.cos(lon),
        (n + alt_m) * cos_lat * np.sin(lon),
        (n * (1.0 - WGS84_E2) + alt_m) * sin_lat,
    ])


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
    d_ecef = geodetic_to_ecef(lat_deg, lon_deg, alt_m) - geodetic_to_ecef(ref_lat_deg, ref_lon_deg, ref_alt_m)

    lat, lon = np.radians(ref_lat_deg), np.radians(ref_lon_deg)
    sin_lat, cos_lat = np.sin(lat), np.cos(lat)
    sin_lon, cos_lon = np.sin(lon), np.cos(lon)
    # Rows are the east, north and up unit vectors at the reference, in ECEF.
    R_enu_ecef = np.array([
        [-sin_lon, cos_lon, 0.0],
        [-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat],
        [cos_lat * cos_lon, cos_lat * sin_lon, sin_lat],
    ])
    return R_enu_ecef @ d_ecef


def rotation_body_to_enu(roll_deg: float, pitch_deg: float, heading_deg: float) -> np.ndarray:
    """Rotation matrix taking body-frame vectors into the ENU world frame.

    Aerospace ZYX sequence: heading about the down axis, then pitch about the
    (new) right-wing axis, then roll about the (new) nose axis. That product is
    the body-to-NED rotation; R_ENU_NED then relabels NED axes as ENU.

    Inputs:
        roll_deg: positive right wing down.
        pitch_deg: positive nose up.
        heading_deg: true heading, clockwise from north.

    Returns:
        np.ndarray of shape (3, 3): R_enu_body, so v_enu = R_enu_body @ v_body.
    """
    roll, pitch, heading = np.radians([roll_deg, pitch_deg, heading_deg])
    R_ned_body = _rot_z(heading) @ _rot_y(pitch) @ _rot_x(roll)
    return R_ENU_NED @ R_ned_body


def rotation_camera_to_body(
    cam_pitch_deg: float = 0.0,
    cam_yaw_deg: float = 0.0,
) -> np.ndarray:
    """Rotation matrix taking camera-frame vectors into the body frame.

    With zero mounting angles the optical axis (camera +z) points along body +x,
    camera +x along body +y (right wing) and camera +y along body +z (down).
    The mount pans first (about body z), then tilts (about the panned y axis),
    the same order as heading then pitch for the aircraft. There is no mount roll.

    Inputs:
        cam_pitch_deg: camera tilt relative to the body x axis, positive up.
        cam_yaw_deg: camera pan relative to the body x axis, positive right.

    Returns:
        np.ndarray of shape (3, 3): R_body_cam, so v_body = R_body_cam @ v_cam.
    """
    pitch, yaw = np.radians([cam_pitch_deg, cam_yaw_deg])
    return _rot_z(yaw) @ _rot_y(pitch) @ R_BODY_CAM_ZERO
