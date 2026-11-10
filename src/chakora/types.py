"""Shared record types passed between modules (BUILD_PLAN section 3).

Every module talks through these, so swapping synthetic corners for the real
detector, or IPPE for another solver, changes nothing downstream.

Conventions:
  - World frame is ENU with the origin at the landing threshold, metres.
  - R_enu_body takes body vectors (x forward, y right, z down) into ENU.
  - Pixels are (u, v), u right and v down from the top-left.
  - Corner order everywhere: near-left, near-right, far-right, far-left,
    as seen on final approach.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

CaptureMode = Literal["placed", "flown"]
Condition = Literal["day", "dusk", "night", "fog", "rain"]
PoseMethod = Literal["ippe", "lights"]
Integrity = Literal["ok", "degraded", "go_around"]

CORNER_NAMES = ("near_left", "near_right", "far_right", "far_left")


def _check(name: str, value: np.ndarray | None, shape: tuple[int, ...]) -> None:
    if value is not None and np.shape(value) != shape:
        raise ValueError(f"{name} must have shape {shape}, got {np.shape(value)}")


@dataclass
class FrameRecord:
    """One row of the dataset, one per image."""

    frame_id: str
    approach_id: str
    capture_mode: CaptureMode
    t_sim: float
    image_path: str

    # True aircraft state.
    lat: float
    lon: float
    alt_msl: float
    roll: float
    pitch: float
    heading_true: float

    # Derived from the state.
    pos_enu: np.ndarray  # (3,)
    R_enu_body: np.ndarray  # (3, 3)

    # Camera, constant per dataset.
    K: np.ndarray  # (3, 3)
    R_body_cam: np.ndarray  # (3, 3)
    cam_offset_body: np.ndarray  # (3,)

    # Auto-labels.
    corners_px: np.ndarray  # (4, 2)
    corners_visible: np.ndarray  # (4,) bool
    mask_path: str | None = None

    # Flown capture: gap between the image and state samples, seconds.
    state_image_dt_s: float = 0.0

    condition: Condition = "day"
    visibility_m: float = float("nan")
    sun_elev_deg: float = float("nan")

    def __post_init__(self) -> None:
        _check("pos_enu", self.pos_enu, (3,))
        _check("R_enu_body", self.R_enu_body, (3, 3))
        _check("K", self.K, (3, 3))
        _check("R_body_cam", self.R_body_cam, (3, 3))
        _check("cam_offset_body", self.cam_offset_body, (3,))
        _check("corners_px", self.corners_px, (4, 2))
        _check("corners_visible", self.corners_visible, (4,))


@dataclass
class CornerDetection:
    """Detector output for one frame."""

    t: float
    corners_px: np.ndarray  # (4, 2)
    conf: np.ndarray  # (4,)
    sigma_px: np.ndarray  # (4,) one-sigma corner noise, pixels
    valid: bool = True
    cov_px: np.ndarray | None = None  # (4, 2, 2), when the detector gives full covariances

    def __post_init__(self) -> None:
        _check("corners_px", self.corners_px, (4, 2))
        _check("conf", self.conf, (4,))
        _check("sigma_px", self.sigma_px, (4,))
        _check("cov_px", self.cov_px, (4, 2, 2))


@dataclass
class LightDetections:
    """Night detector output for one frame."""

    t: float
    blobs_px: np.ndarray  # (N, 2)
    intensity: np.ndarray  # (N,)

    def __post_init__(self) -> None:
        blobs = np.asarray(self.blobs_px)
        if blobs.ndim != 2 or blobs.shape[1] != 2:
            raise ValueError(f"blobs_px must have shape (N, 2), got {blobs.shape}")
        _check("intensity", self.intensity, (blobs.shape[0],))


@dataclass
class PoseEstimate:
    """Aircraft pose from a single image."""

    t: float
    pos_enu: np.ndarray  # (3,)
    R_enu_body: np.ndarray  # (3, 3)
    method: PoseMethod
    reproj_rms_px: float
    cov: np.ndarray | None = None  # (6, 6): position (ENU, m) then rotation vector (rad)

    def __post_init__(self) -> None:
        _check("pos_enu", self.pos_enu, (3,))
        _check("R_enu_body", self.R_enu_body, (3, 3))
        _check("cov", self.cov, (6, 6))


@dataclass
class NavState:
    """Filter output."""

    t: float
    pos_enu: np.ndarray  # (3,)
    vel_enu: np.ndarray  # (3,)
    q_enu_body: np.ndarray  # (4,) unit quaternion, scalar first
    bias_acc: np.ndarray  # (3,)
    bias_gyro: np.ndarray  # (3,)
    cov: np.ndarray  # (15, 15)
    integrity: Integrity = "ok"

    def __post_init__(self) -> None:
        _check("pos_enu", self.pos_enu, (3,))
        _check("vel_enu", self.vel_enu, (3,))
        _check("q_enu_body", self.q_enu_body, (4,))
        _check("bias_acc", self.bias_acc, (3,))
        _check("bias_gyro", self.bias_gyro, (3,))
        _check("cov", self.cov, (15, 15))


@dataclass
class Guidance:
    """Pilot and autopilot facing deviations.

    Signs: loc_dev_deg and lateral_m are positive when the aircraft is RIGHT of
    the centreline; gs_dev_deg and vertical_m are positive when it is ABOVE the
    glide path. dist_to_thr_m is positive before the threshold.
    """

    t: float
    loc_dev_deg: float
    gs_dev_deg: float
    lateral_m: float
    vertical_m: float
    dist_to_thr_m: float
    height_agl_m: float
