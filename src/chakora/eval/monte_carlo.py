"""Monte Carlo of single-image pose error from noisy runway corners (Phase 3a).

For each true pose, the true corners are projected, Gaussian pixel noise is
added, and the pose is solved again. Errors are reported in runway axes
(lateral, along-track, vertical) and as guidance angles, next to the spread
predicted by the first-order covariance.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from chakora.pose.aided import AttitudePrior, refine_with_attitude_prior
from chakora.pose.covariance import pose_covariance, project_corners, rotation_from_vector
from chakora.pose.guidance import ApproachGeometry, compute_guidance
from chakora.pose.ippe import PoseError, solve_runway_pose

UP = np.array([0.0, 0.0, 1.0])


@dataclass(frozen=True)
class Scene:
    """Everything fixed across trials."""

    corners_enu: np.ndarray  # (4, 3)
    K: np.ndarray
    R_body_cam: np.ndarray
    cam_offset_body: np.ndarray
    glide_path_deg: float = 3.0

    @property
    def approach(self) -> ApproachGeometry:
        return ApproachGeometry.from_corners(self.corners_enu, glide_path_deg=self.glide_path_deg)


@dataclass(frozen=True)
class PointResult:
    """Statistics for one (true pose, noise level)."""

    dist_m: float
    lateral_offset_m: float
    sigma_px: float
    n_trials: int
    n_failed: int  # no plausible pose
    n_wrong: int  # the other IPPE candidate was closer to the truth than the chosen one
    rms_lateral_m: float
    rms_along_m: float
    rms_vertical_m: float
    rms_loc_deg: float
    rms_gs_deg: float
    rms_attitude_deg: float
    pred_lateral_m: float
    pred_along_m: float
    pred_vertical_m: float
    attitude_sigma_deg: tuple[float, float, float] | None = None  # None: vision only

    def as_dict(self) -> dict:
        return asdict(self)


def true_pose(scene: Scene, dist_m: float, lateral_offset_m: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Aircraft on the glide path, level, pointing along the runway. Returns (pos_enu, R_enu_body)."""
    geom = scene.approach
    height = dist_m * np.tan(np.radians(scene.glide_path_deg))
    pos = geom.threshold_enu - dist_m * geom.axis_enu + lateral_offset_m * geom.right_enu + height * UP
    # Level body axes written in ENU: x forward along the runway, y right, z down.
    R_enu_body = np.column_stack([geom.axis_enu, geom.right_enu, -UP])
    return pos, R_enu_body


def _rotation_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    # Stable for small angles, unlike arccos of the trace.
    skew = Ra.T @ Rb - Rb.T @ Ra
    sin_angle = 0.5 * np.linalg.norm([skew[2, 1], skew[0, 2], skew[1, 0]])
    cos_angle = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return float(np.degrees(np.arctan2(sin_angle, cos_angle)))


def run_point(
    scene: Scene,
    dist_m: float,
    sigma_px: float,
    n_trials: int,
    rng: np.random.Generator,
    lateral_offset_m: float = 0.0,
    attitude_sigma_deg: tuple[float, float, float] | None = None,
) -> PointResult:
    """Monte Carlo at one true pose and one noise level.

    With attitude_sigma_deg (roll, pitch, yaw), every trial also gets a noisy attitude
    measurement with those one-sigma errors, used as a prior by the solver.
    """
    geom = scene.approach
    pos, R_enu_body = true_pose(scene, dist_m, lateral_offset_m)
    clean_px = project_corners(pos, R_enu_body, scene.corners_enu, scene.K, scene.R_body_cam, scene.cam_offset_body)
    if not np.isfinite(clean_px).all():
        raise ValueError(f"runway not fully in front of the camera at {dist_m} m")
    truth = compute_guidance(pos, geom)
    cam_pos_true = pos + R_enu_body @ scene.cam_offset_body

    noise = rng.normal(0.0, sigma_px, size=(n_trials, 4, 2))
    if attitude_sigma_deg is not None:
        attitude_noise = rng.normal(0.0, np.radians(attitude_sigma_deg), size=(n_trials, 3))  # body axes
    pos_err, loc_err, gs_err, att_err = [], [], [], []
    n_failed = n_wrong = 0
    for k in range(n_trials):
        prior = None
        if attitude_sigma_deg is not None:
            prior = AttitudePrior(R_enu_body @ rotation_from_vector(attitude_noise[k]), attitude_sigma_deg)
        try:
            result = solve_runway_pose(clean_px + noise[k], scene.corners_enu, scene.K, scene.R_body_cam,
                                       scene.cam_offset_body, sigma_px=sigma_px, attitude_prior=prior)
        except PoseError:
            n_failed += 1
            continue
        dists = [np.linalg.norm(c.position - cam_pos_true) for c in result.candidates]
        if int(np.argmin(dists)) != 0:
            n_wrong += 1
        est = result.estimate
        guidance = compute_guidance(est.pos_enu, geom)
        pos_err.append(est.pos_enu - pos)
        loc_err.append(guidance.loc_dev_deg - truth.loc_dev_deg)
        gs_err.append(guidance.gs_dev_deg - truth.gs_dev_deg)
        att_err.append(_rotation_angle_deg(R_enu_body, est.R_enu_body))

    def rms(values) -> float:
        return float(np.sqrt(np.mean(np.square(values)))) if len(values) else float("nan")

    pos_err = np.array(pos_err).reshape(-1, 3)
    if attitude_sigma_deg is None:
        cov = pose_covariance(pos, R_enu_body, scene.corners_enu, scene.K, scene.R_body_cam,
                              scene.cam_offset_body, sigma_px)
    else:
        cov = refine_with_attitude_prior(pos, R_enu_body, clean_px, scene.corners_enu, scene.K, scene.R_body_cam,
                                         scene.cam_offset_body, AttitudePrior(R_enu_body, attitude_sigma_deg),
                                         sigma_px)[2]
    cov = cov[:3, :3]

    def predicted(direction: np.ndarray) -> float:
        return float(np.sqrt(direction @ cov @ direction))

    return PointResult(
        dist_m=float(dist_m),
        lateral_offset_m=float(lateral_offset_m),
        sigma_px=float(sigma_px),
        n_trials=n_trials,
        n_failed=n_failed,
        n_wrong=n_wrong,
        rms_lateral_m=rms(pos_err @ geom.right_enu),
        rms_along_m=rms(pos_err @ geom.axis_enu),
        rms_vertical_m=rms(pos_err @ UP),
        rms_loc_deg=rms(loc_err),
        rms_gs_deg=rms(gs_err),
        rms_attitude_deg=rms(att_err),
        pred_lateral_m=predicted(geom.right_enu),
        pred_along_m=predicted(geom.axis_enu),
        pred_vertical_m=predicted(UP),
        attitude_sigma_deg=None if attitude_sigma_deg is None else tuple(attitude_sigma_deg),
    )


def run_sweep(
    scene: Scene,
    distances_m: list[float],
    sigmas_px: list[float],
    n_trials: int,
    seed: int,
    lateral_offset_m: float = 0.0,
    attitude_sigma_deg: tuple[float, float, float] | None = None,
) -> list[PointResult]:
    """Every distance at every noise level. Each point gets its own seeded stream, so adding
    a distance or a noise level does not change the other points."""
    results = []
    for i, dist in enumerate(distances_m):
        for j, sigma in enumerate(sigmas_px):
            rng = np.random.default_rng([seed, i, j])
            results.append(run_point(scene, dist, sigma, n_trials, rng, lateral_offset_m, attitude_sigma_deg))
    return results
