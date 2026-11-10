"""Pose covariance from the reprojection Jacobian.

For small pixel noise the pose estimate is a least-squares fit of six pose
parameters to eight pixel coordinates, so its covariance is (J^T W J)^-1, where
J is the Jacobian of the corner pixels with respect to the pose and W is the
inverse pixel covariance.

Pose parameters, in this order (the same as PoseEstimate.cov):
  - position: aircraft pos_enu, metres
  - rotation: a small rotation vector in the WORLD frame, radians, applied on the
    left: R_enu_body -> exp(dtheta) @ R_enu_body
"""

from __future__ import annotations

import cv2
import numpy as np

from chakora.geometry.camera import camera_pose_from_aircraft, project_points


def project_corners(
    pos_enu: np.ndarray,
    R_enu_body: np.ndarray,
    corners_enu: np.ndarray,
    K: np.ndarray,
    R_body_cam: np.ndarray,
    cam_offset_body: np.ndarray | None = None,
) -> np.ndarray:
    """Corner pixels (4, 2) for an aircraft pose. NaN where a corner is behind the camera."""
    R_cam_world, t_cam_world = camera_pose_from_aircraft(pos_enu, R_enu_body, R_body_cam, cam_offset_body)
    pixels, _ = project_points(corners_enu, R_cam_world, t_cam_world, K)
    return pixels


def rotation_from_vector(rotvec: np.ndarray) -> np.ndarray:
    """Rotation matrix for a rotation vector (axis times angle, radians)."""
    return cv2.Rodrigues(np.asarray(rotvec, dtype=np.float64).reshape(3, 1))[0]


def pose_jacobian(
    pos_enu: np.ndarray,
    R_enu_body: np.ndarray,
    corners_enu: np.ndarray,
    K: np.ndarray,
    R_body_cam: np.ndarray,
    cam_offset_body: np.ndarray | None = None,
    step_m: float = 1e-3,
    step_rad: float = 1e-6,
) -> np.ndarray:
    """d(pixels) / d(pose), shape (8, 6), by central differences.

    Rows are u0, v0, u1, v1, ...; columns are position (3) then rotation (3).
    """
    pos_enu = np.asarray(pos_enu, dtype=np.float64)
    R_enu_body = np.asarray(R_enu_body, dtype=np.float64)

    def pixels(d_pos: np.ndarray, d_rot: np.ndarray) -> np.ndarray:
        R = rotation_from_vector(d_rot) @ R_enu_body
        return project_corners(pos_enu + d_pos, R, corners_enu, K, R_body_cam, cam_offset_body).ravel()

    J = np.empty((8, 6))
    zero = np.zeros(3)
    for i in range(3):
        d = np.zeros(3)
        d[i] = step_m
        J[:, i] = (pixels(d, zero) - pixels(-d, zero)) / (2.0 * step_m)
        d[i] = step_rad
        J[:, 3 + i] = (pixels(zero, d) - pixels(zero, -d)) / (2.0 * step_rad)
    if not np.isfinite(J).all():
        raise ValueError("a runway corner is behind the camera; the Jacobian is undefined")
    return J


def pose_covariance(
    pos_enu: np.ndarray,
    R_enu_body: np.ndarray,
    corners_enu: np.ndarray,
    K: np.ndarray,
    R_body_cam: np.ndarray,
    cam_offset_body: np.ndarray | None = None,
    sigma_px: float | np.ndarray = 1.0,
) -> np.ndarray:
    """First-order pose covariance (6, 6) for independent, isotropic corner noise.

    sigma_px is one value for all corners or one per corner (4,).
    """
    J = pose_jacobian(pos_enu, R_enu_body, corners_enu, K, R_body_cam, cam_offset_body)
    sigma = np.broadcast_to(np.asarray(sigma_px, dtype=np.float64), (4,))
    if (sigma <= 0).any():
        raise ValueError("sigma_px must be positive")
    weights = np.repeat(1.0 / sigma**2, 2)  # one weight per pixel coordinate
    information = J.T @ (weights[:, None] * J)
    return np.linalg.inv(information)


def position_covariance_known_attitude(
    pos_enu: np.ndarray,
    R_enu_body: np.ndarray,
    corners_enu: np.ndarray,
    K: np.ndarray,
    R_body_cam: np.ndarray,
    cam_offset_body: np.ndarray | None = None,
    sigma_px: float | np.ndarray = 1.0,
) -> np.ndarray:
    """Position covariance (3, 3) if the attitude were known exactly.

    This is the best any attitude reference could do, and is what a small-angle
    error budget implicitly assumes.
    """
    J = pose_jacobian(pos_enu, R_enu_body, corners_enu, K, R_body_cam, cam_offset_body)[:, :3]
    sigma = np.broadcast_to(np.asarray(sigma_px, dtype=np.float64), (4,))
    weights = np.repeat(1.0 / sigma**2, 2)
    return np.linalg.inv(J.T @ (weights[:, None] * J))
