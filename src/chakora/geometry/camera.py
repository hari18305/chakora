"""Pinhole camera model.

HAND-WRITTEN CORE: implement these yourself. Do not let AI fill them in.
"""

from __future__ import annotations

import numpy as np


def intrinsics_from_fov(width_px: int, height_px: int, hfov_deg: float) -> np.ndarray:
    """Build the intrinsic matrix K for an ideal pinhole camera.

    Assumes square pixels, zero skew and the principal point at the image centre.

    Inputs:
        width_px, height_px: image size in pixels.
        hfov_deg: HORIZONTAL field of view in degrees.

    Returns:
        np.ndarray of shape (3, 3):
            [[fx, 0, cx],
             [0, fy, cy],
             [0,  0,  1]]
    """
    raise NotImplementedError("TODO(hand-written): intrinsics_from_fov")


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
            Pixels for points behind the camera are not meaningful.
    """
    raise NotImplementedError("TODO(hand-written): project_points")


def camera_pose_from_aircraft(
    aircraft_pos_enu: np.ndarray,
    R_enu_body: np.ndarray,
    R_body_cam: np.ndarray,
    cam_offset_body: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Turn an aircraft state into the extrinsics used by project_points.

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
    raise NotImplementedError("TODO(hand-written): camera_pose_from_aircraft")
