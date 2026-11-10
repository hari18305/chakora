"""Pinhole camera model."""

from __future__ import annotations

import numpy as np

# Points closer to the camera plane than this are treated as behind it.
MIN_DEPTH_M = 1e-6


def intrinsics_from_fov(width_px: int, height_px: int, hfov_deg: float) -> np.ndarray:
    """Build the intrinsic matrix K for an ideal pinhole camera.

    Assumes square pixels, zero skew and the principal point at the image centre.
    A ray at half the horizontal FOV must land on the image edge, half the width
    from the centre, so fx = (width / 2) / tan(hfov / 2). Square pixels give fy = fx.

    Inputs:
        width_px, height_px: image size in pixels.
        hfov_deg: HORIZONTAL field of view in degrees.

    Returns:
        np.ndarray of shape (3, 3):
            [[fx, 0, cx],
             [0, fy, cy],
             [0,  0,  1]]
    """
    if not 0.0 < hfov_deg < 180.0:
        raise ValueError(f"hfov_deg must be in (0, 180), got {hfov_deg}")
    f = (width_px / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
    return np.array([
        [f, 0.0, width_px / 2.0],
        [0.0, f, height_px / 2.0],
        [0.0, 0.0, 1.0],
    ])


def project_points(
    points_world: np.ndarray,
    R_cam_world: np.ndarray,
    t_cam_world: np.ndarray,
    K: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D world points into pixel coordinates.

    The chain is: X_cam = R_cam_world @ X_world + t_cam_world, then
    pixel = K @ X_cam, divided by depth.

    Inputs:
        points_world: (N, 3) points in the world (ENU) frame, metres.
        R_cam_world: (3, 3) rotation taking world vectors into the camera frame.
        t_cam_world: (3,) world origin expressed in the camera frame, metres.
        K: (3, 3) intrinsic matrix.

    Returns:
        pixels: (N, 2) array of (u, v), u to the right and v down from the top-left.
        in_front: (N,) bool array, True where the point has positive camera depth.
            Pixels for points behind the camera are NaN.
    """
    points_world = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
    points_cam = points_world @ np.asarray(R_cam_world).T + np.asarray(t_cam_world)
    depth = points_cam[:, 2]
    in_front = depth > MIN_DEPTH_M

    pixels = np.full((points_world.shape[0], 2), np.nan)
    homogeneous = points_cam[in_front] @ np.asarray(K).T
    pixels[in_front] = homogeneous[:, :2] / homogeneous[:, 2:3]
    return pixels, in_front


def camera_pose_from_aircraft(
    aircraft_pos_enu: np.ndarray,
    R_enu_body: np.ndarray,
    R_body_cam: np.ndarray,
    cam_offset_body: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Turn an aircraft state into the extrinsics used by project_points.

    The camera centre in the world is the aircraft position plus the mount
    offset rotated out of body axes. The camera-to-world rotation chains the
    mount and the attitude; the extrinsics are its inverse.

    Inputs:
        aircraft_pos_enu: (3,) aircraft reference point in ENU, metres.
        R_enu_body: (3, 3) from frames.rotation_body_to_enu.
        R_body_cam: (3, 3) from frames.rotation_camera_to_body.
        cam_offset_body: (3,) camera position relative to the aircraft reference
            point, in body axes, metres. None means the camera sits at the reference.

    Returns:
        R_cam_world: (3, 3)
        t_cam_world: (3,)
    """
    R_enu_body = np.asarray(R_enu_body, dtype=np.float64)
    offset = np.zeros(3) if cam_offset_body is None else np.asarray(cam_offset_body, dtype=np.float64)

    cam_pos_enu = np.asarray(aircraft_pos_enu, dtype=np.float64) + R_enu_body @ offset
    R_cam_world = (R_enu_body @ np.asarray(R_body_cam, dtype=np.float64)).T
    t_cam_world = -R_cam_world @ cam_pos_enu
    return R_cam_world, t_cam_world
