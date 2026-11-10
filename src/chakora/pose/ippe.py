"""Aircraft pose from the four runway corners (planar PnP, IPPE).

Four coplanar points give two candidate poses. IPPE returns both; this module
picks one by plausibility (the camera must be above the runway plane and before
the far end) and then by reprojection error, and reports how close the rejected
candidate was so callers can see when the choice was fragile.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from chakora.types import PoseEstimate


class PoseError(RuntimeError):
    """No usable pose could be computed from the corners."""


@dataclass(frozen=True)
class CameraPose:
    """One PnP candidate, in world (ENU) terms."""

    R_cam_world: np.ndarray  # (3, 3): X_cam = R_cam_world @ X_world + t_cam_world
    t_cam_world: np.ndarray  # (3,)
    reproj_rms_px: float
    plausible: bool

    @property
    def position(self) -> np.ndarray:
        """Camera centre in the world frame."""
        return -self.R_cam_world.T @ self.t_cam_world


@dataclass(frozen=True)
class RunwayPose:
    """Result of solve_runway_pose."""

    estimate: PoseEstimate  # aircraft pose
    camera: CameraPose  # the chosen candidate
    candidates: tuple[CameraPose, ...]  # all candidates, best first
    ambiguity_ratio: float  # chosen rms / runner-up rms; near 1 means a fragile choice, 0 means none


def reprojection_rms(corners_px: np.ndarray, corners_world: np.ndarray, R: np.ndarray, t: np.ndarray,
                     K: np.ndarray) -> float:
    """RMS pixel distance between measured corners and the corners projected through (R, t)."""
    cam = corners_world @ R.T + t
    proj = cam @ K.T
    px = proj[:, :2] / proj[:, 2:3]
    return float(np.sqrt(np.mean(np.sum((px - corners_px) ** 2, axis=1))))


def _is_plausible(position: np.ndarray, corners_world: np.ndarray) -> bool:
    """Camera above the runway plane and before the far edge, as seen along the runway."""
    near_mid = (corners_world[0] + corners_world[1]) / 2
    far_mid = (corners_world[2] + corners_world[3]) / 2
    axis = far_mid - near_mid
    length = np.linalg.norm(axis)
    axis = axis / length
    normal = np.cross(corners_world[1] - corners_world[0], axis)  # right x forward = up for ENU corners
    normal = normal / np.linalg.norm(normal)
    rel = position - near_mid
    return bool(rel @ normal > 0.0 and rel @ axis < length)


def solve_camera_poses(
    corners_px: np.ndarray, corners_world: np.ndarray, K: np.ndarray, refine: bool = True
) -> tuple[CameraPose, ...]:
    """All IPPE candidates for the camera pose, plausible ones first, then by reprojection error.

    With refine=True each candidate is polished to the least-squares pose.
    """
    corners_px = np.asarray(corners_px, dtype=np.float64)
    corners_world = np.asarray(corners_world, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    if corners_px.shape != (4, 2):
        raise ValueError(f"corners_px must be (4, 2), got {corners_px.shape}")
    if corners_world.shape != (4, 3):
        raise ValueError(f"corners_world must be (4, 3), got {corners_world.shape}")
    if not np.isfinite(corners_px).all():
        raise PoseError("corners_px contains non-finite values")

    try:
        n, rvecs, tvecs, _ = cv2.solvePnPGeneric(
            corners_world.reshape(-1, 1, 3), corners_px.reshape(-1, 1, 2), K, None, flags=cv2.SOLVEPNP_IPPE
        )
    except cv2.error as e:
        raise PoseError(f"solvePnP failed: {e}") from e
    if n == 0:
        raise PoseError("solvePnP returned no solution")

    candidates = []
    for rvec, tvec in zip(rvecs, tvecs, strict=True):
        if refine:
            # IPPE is a closed-form solution through the homography; it does not minimise
            # reprojection error. Polishing each candidate with Levenberg-Marquardt does,
            # which cuts the pose noise several-fold at close range.
            rvec, tvec = cv2.solvePnPRefineLM(
                corners_world.reshape(-1, 1, 3), corners_px.reshape(-1, 1, 2), K, None, rvec.copy(), tvec.copy()
            )
        R, _ = cv2.Rodrigues(rvec)
        t = np.asarray(tvec, dtype=np.float64).ravel()
        if not (np.isfinite(R).all() and np.isfinite(t).all()):
            continue
        rms = reprojection_rms(corners_px, corners_world, R, t, K)
        candidates.append(CameraPose(R, t, rms, _is_plausible(-R.T @ t, corners_world)))
    if not candidates:
        raise PoseError("solvePnP returned only non-finite solutions")
    candidates.sort(key=lambda c: (not c.plausible, c.reproj_rms_px))
    return tuple(candidates)


def aircraft_pose_from_camera(
    R_cam_world: np.ndarray,
    t_cam_world: np.ndarray,
    R_body_cam: np.ndarray,
    cam_offset_body: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Undo the camera mount: camera extrinsics -> (aircraft pos_enu, R_enu_body).

    This is the inverse of geometry.camera.camera_pose_from_aircraft.
    """
    R_enu_cam = np.asarray(R_cam_world).T
    cam_pos = -R_enu_cam @ np.asarray(t_cam_world)
    R_enu_body = R_enu_cam @ np.asarray(R_body_cam).T
    offset = np.zeros(3) if cam_offset_body is None else np.asarray(cam_offset_body, dtype=np.float64)
    return cam_pos - R_enu_body @ offset, R_enu_body


def solve_runway_pose(
    corners_px: np.ndarray,
    corners_enu: np.ndarray,
    K: np.ndarray,
    R_body_cam: np.ndarray,
    cam_offset_body: np.ndarray | None = None,
    t: float = 0.0,
    refine: bool = True,
) -> RunwayPose:
    """Aircraft pose from the four runway corners in one image.

    Inputs:
        corners_px: (4, 2) pixels, order near-left, near-right, far-right, far-left.
        corners_enu: (4, 3) the same corners in ENU, metres (geometry.runway.runway_corners_enu).
        K: (3, 3) intrinsics.
        R_body_cam, cam_offset_body: the camera mount.
        t: timestamp copied into the estimate.
        refine: polish the IPPE candidates by minimising reprojection error (recommended).

    Raises PoseError when no candidate is plausible.
    """
    candidates = solve_camera_poses(corners_px, corners_enu, K, refine=refine)
    best = candidates[0]
    if not best.plausible:
        raise PoseError("no physically plausible pose (camera below the runway plane or past the far end)")

    ambiguity = 0.0
    if len(candidates) > 1 and candidates[1].plausible:
        runner_up = candidates[1].reproj_rms_px
        ambiguity = 1.0 if runner_up == 0.0 else min(1.0, best.reproj_rms_px / runner_up)

    pos_enu, R_enu_body = aircraft_pose_from_camera(best.R_cam_world, best.t_cam_world, R_body_cam, cam_offset_body)
    estimate = PoseEstimate(t=t, pos_enu=pos_enu, R_enu_body=R_enu_body, method="ippe",
                            reproj_rms_px=best.reproj_rms_px)
    return RunwayPose(estimate=estimate, camera=best, candidates=candidates, ambiguity_ratio=ambiguity)
