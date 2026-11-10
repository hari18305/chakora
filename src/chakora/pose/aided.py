"""Pose from runway corners with an attitude prior from the inertial sensors.

Four corners of a long, narrow runway fix the direction to the runway very well
but the camera's roll poorly, and a roll error swings the estimated position
sideways by (height above the runway) x (roll error). An attitude reference
measures roll and pitch against gravity far better than the image can, so
feeding it in as a prior removes most of the lateral and vertical error.

The estimate minimises

    sum over corners of |projected - measured|^2 / sigma_px^2
      + theta^T  Sigma_att^-1  theta

where theta is the rotation vector from the prior attitude to the estimate.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from chakora.pose.covariance import pose_jacobian, project_corners, rotation_from_vector


@dataclass(frozen=True)
class AttitudePrior:
    """Attitude from an inertial reference, with one-sigma errors about the body axes.

    sigma_deg is (roll, pitch, yaw): rotations about body x (nose), y (right wing) and z (down).
    Roll and pitch are referenced to gravity and are usually much better than yaw.
    """

    R_enu_body: np.ndarray
    sigma_deg: tuple[float, float, float]

    def __post_init__(self) -> None:
        if np.shape(self.R_enu_body) != (3, 3):
            raise ValueError("R_enu_body must be (3, 3)")
        if len(self.sigma_deg) != 3 or min(self.sigma_deg) <= 0.0:
            raise ValueError("sigma_deg needs three positive values (roll, pitch, yaw)")

    @property
    def information_world(self) -> np.ndarray:
        """Inverse covariance of the attitude error as a WORLD-frame rotation vector, 1/rad^2."""
        R = np.asarray(self.R_enu_body, dtype=np.float64)
        inv_var = 1.0 / np.radians(self.sigma_deg) ** 2
        return R @ np.diag(inv_var) @ R.T


def _rotation_vector(R: np.ndarray) -> np.ndarray:
    return cv2.Rodrigues(R)[0].ravel()


def refine_with_attitude_prior(
    pos_enu: np.ndarray,
    R_enu_body: np.ndarray,
    corners_px: np.ndarray,
    corners_enu: np.ndarray,
    K: np.ndarray,
    R_body_cam: np.ndarray,
    cam_offset_body: np.ndarray | None,
    prior: AttitudePrior,
    sigma_px: float | np.ndarray = 1.0,
    max_iterations: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gauss-Newton fit of the aircraft pose to the corners and the attitude prior.

    Starts from (pos_enu, R_enu_body), normally the vision-only solution.
    Returns (pos_enu, R_enu_body, cov), with cov (6, 6) ordered position then
    world-frame rotation vector, the same as chakora.pose.covariance.
    """
    pos = np.asarray(pos_enu, dtype=np.float64).copy()
    R = np.asarray(R_enu_body, dtype=np.float64).copy()
    corners_px = np.asarray(corners_px, dtype=np.float64)
    R_prior = np.asarray(prior.R_enu_body, dtype=np.float64)
    info_att = prior.information_world
    weights = np.repeat(1.0 / np.broadcast_to(np.asarray(sigma_px, dtype=np.float64), (4,)) ** 2, 2)

    def cost_terms(p: np.ndarray, rot: np.ndarray):
        residual = (project_corners(p, rot, corners_enu, K, R_body_cam, cam_offset_body) - corners_px).ravel()
        theta = _rotation_vector(rot @ R_prior.T)
        if not np.isfinite(residual).all():
            return None
        return residual, theta, float(residual @ (weights * residual) + theta @ info_att @ theta)

    current = cost_terms(pos, R)
    if current is None:
        raise ValueError("a runway corner is behind the camera at the starting pose")

    damping = 1e-3
    H = None
    for _ in range(max_iterations):
        residual, theta, cost = current
        J = pose_jacobian(pos, R, corners_enu, K, R_body_cam, cam_offset_body)
        H = J.T @ (weights[:, None] * J)
        H[3:, 3:] += info_att
        gradient = J.T @ (weights * residual)
        gradient[3:] += info_att @ theta

        # Levenberg-Marquardt: raise the damping until the step lowers the cost.
        for _ in range(12):
            step = -np.linalg.solve(H + damping * np.diag(np.diag(H)), gradient)
            trial_pos = pos + step[:3]
            trial_R = rotation_from_vector(step[3:]) @ R
            trial = cost_terms(trial_pos, trial_R)
            if trial is not None and trial[2] <= cost:
                break
            damping *= 10.0
        else:
            break  # no step helps: converged as far as it will go

        pos, R, current = trial_pos, trial_R, trial
        damping = max(damping / 10.0, 1e-9)
        if np.linalg.norm(step[:3]) < 1e-6 and np.linalg.norm(step[3:]) < 1e-10:
            break

    J = pose_jacobian(pos, R, corners_enu, K, R_body_cam, cam_offset_body)
    H = J.T @ (weights[:, None] * J)
    H[3:, 3:] += info_att
    return pos, R, np.linalg.inv(H)
