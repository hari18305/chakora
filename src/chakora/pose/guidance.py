"""ILS-style guidance from an aircraft position in the runway ENU frame.

Vision measures angles well and range poorly (BUILD_PLAN section 2), so the
primary outputs are angular deviations, like an ILS localizer and glideslope.

Signs: lateral and localizer deviations are positive when the aircraft is RIGHT
of the centreline (as seen on final); vertical and glideslope deviations are
positive when it is ABOVE the glide path.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chakora.types import Guidance

UP = np.array([0.0, 0.0, 1.0])


@dataclass(frozen=True)
class ApproachGeometry:
    """Where the virtual localizer and glideslope sit, in the runway ENU frame.

    threshold_enu: the landing threshold (the ENU origin in this project).
    axis_enu: unit horizontal vector along the runway in the landing direction.
    loc_origin_along_m: localizer reference, metres past the threshold along the
        axis. A real localizer antenna sits beyond the far end of the runway.
    gs_origin_along_m: where the glide path meets the runway surface, metres
        past the threshold. 0 puts the aim point on the threshold.
    glide_path_deg: glide path angle.
    """

    threshold_enu: np.ndarray
    axis_enu: np.ndarray
    loc_origin_along_m: float
    gs_origin_along_m: float = 0.0
    glide_path_deg: float = 3.0

    def __post_init__(self) -> None:
        axis = np.asarray(self.axis_enu, dtype=np.float64)
        if axis.shape != (3,) or abs(np.linalg.norm(axis) - 1.0) > 1e-6:
            raise ValueError("axis_enu must be a unit 3-vector")
        if abs(axis[2]) > 1e-6:
            raise ValueError("axis_enu must be horizontal")
        if not 0.0 < self.glide_path_deg < 90.0:
            raise ValueError("glide_path_deg must be in (0, 90)")

    @classmethod
    def from_corners(cls, corners_enu: np.ndarray, gs_origin_along_m: float = 0.0,
                     glide_path_deg: float = 3.0) -> ApproachGeometry:
        """Build from the four runway corners, with the localizer at the far edge."""
        corners_enu = np.asarray(corners_enu, dtype=np.float64)
        near_mid = (corners_enu[0] + corners_enu[1]) / 2
        far_mid = (corners_enu[2] + corners_enu[3]) / 2
        axis = far_mid - near_mid
        axis[2] = 0.0
        length = float(np.linalg.norm(axis))
        return cls(near_mid, axis / length, loc_origin_along_m=length,
                   gs_origin_along_m=gs_origin_along_m, glide_path_deg=glide_path_deg)

    @property
    def right_enu(self) -> np.ndarray:
        """Unit vector to the pilot's right on final."""
        return np.cross(self.axis_enu, UP)


def compute_guidance(pos_enu: np.ndarray, geom: ApproachGeometry, t: float = 0.0) -> Guidance:
    """Deviations of an aircraft at pos_enu from the approach defined by geom."""
    rel = np.asarray(pos_enu, dtype=np.float64) - geom.threshold_enu
    along = float(rel @ geom.axis_enu)  # negative before the threshold
    lateral = float(rel @ geom.right_enu)
    height = float(rel[2])

    loc_dev = np.degrees(np.arctan2(lateral, geom.loc_origin_along_m - along))

    dist_to_aim = geom.gs_origin_along_m - along
    gs_dev = np.degrees(np.arctan2(height, dist_to_aim)) - geom.glide_path_deg
    vertical = height - dist_to_aim * np.tan(np.radians(geom.glide_path_deg))

    return Guidance(
        t=t,
        loc_dev_deg=float(loc_dev),
        gs_dev_deg=float(gs_dev),
        lateral_m=lateral,
        vertical_m=float(vertical),
        dist_to_thr_m=-along,
        height_agl_m=height,
    )
