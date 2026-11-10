"""End-to-end projection specs: runway corners -> aircraft state -> pixels.

Skipped until frames.py, camera.py and runway.py are all implemented by hand.
The aircraft sits 3 km before the threshold on a 3 deg glide path, wings level,
pointing along the runway, with the project camera.
"""

from pathlib import Path

import numpy as np
import pytest

from chakora.config import load_camera, load_runway
from chakora.geometry import camera, frames
from chakora.geometry import runway as runway_mod

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
RUNWAY = load_runway(CONFIGS / "runway_votv.yaml")
CAM = load_camera(CONFIGS / "camera.yaml")

try:
    frames.rotation_body_to_enu(0.0, 0.0, 0.0)
    frames.rotation_camera_to_body()
    camera.intrinsics_from_fov(640, 480, 60.0)
    camera.camera_pose_from_aircraft(np.zeros(3), np.eye(3), np.eye(3))
    runway_mod.runway_corners_enu(RUNWAY)
    IMPLEMENTED = True
except NotImplementedError:
    IMPLEMENTED = False

pytestmark = pytest.mark.skipif(not IMPLEMENTED, reason="geometry core not implemented yet")

GLIDE_DEG = 3.0
DIST_M = 3000.0


def project(left_m=0.0, above_m=0.0, roll_deg=0.0):
    """Corner pixels for an aircraft offset from the nominal approach point."""
    corners = runway_mod.runway_corners_enu(RUNWAY)
    axis = (corners[2] + corners[3]) / 2 - (corners[0] + corners[1]) / 2
    axis /= np.linalg.norm(axis)
    left = (corners[0] - corners[1]) / np.linalg.norm(corners[0] - corners[1])
    up = np.array([0.0, 0.0, 1.0])

    pos = -DIST_M * axis + (DIST_M * np.tan(np.radians(GLIDE_DEG)) + above_m) * up + left_m * left
    heading = np.degrees(np.arctan2(axis[0], axis[1]))

    K = camera.intrinsics_from_fov(CAM.width_px, CAM.height_px, CAM.hfov_deg)
    R_enu_body = frames.rotation_body_to_enu(roll_deg, 0.0, heading)
    R_body_cam = frames.rotation_camera_to_body(-GLIDE_DEG, 0.0)  # look straight at the threshold
    R, t = camera.camera_pose_from_aircraft(pos, R_enu_body, R_body_cam)
    px, ok = camera.project_points(corners, R, t, K)
    assert ok.all()
    return px


def image_height(px):
    """Near edge to far edge, in pixels."""
    return px[0, 1] - px[3, 1]


def test_threshold_is_at_the_image_centre_on_the_glide_path():
    near_left, near_right, _, _ = project()
    np.testing.assert_allclose((near_left + near_right) / 2, [CAM.width_px / 2, CAM.height_px / 2], atol=1e-6)


def test_runway_is_symmetric_on_the_centreline():
    near_left, near_right, far_right, far_left = project()
    cx = CAM.width_px / 2
    assert near_left[0] < cx < near_right[0]
    assert far_left[0] < cx < far_right[0]
    assert cx - near_left[0] == pytest.approx(near_right[0] - cx, abs=1e-6)
    assert cx - far_left[0] == pytest.approx(far_right[0] - cx, abs=1e-6)
    assert near_left[1] == pytest.approx(near_right[1], abs=1e-6)


def test_far_end_is_higher_and_narrower_than_the_near_end():
    near_left, near_right, far_right, far_left = project()
    assert far_left[1] < near_left[1]  # v grows downward
    assert far_right[0] - far_left[0] < near_right[0] - near_left[0]


def test_near_width_matches_the_small_angle_budget():
    # BUILD_PLAN section 2: about 94 px at 1 km, so about 31 px at 3 km (a little more with the asphalt margin).
    near_left, near_right, _, _ = project()
    fx = (CAM.width_px / 2) / np.tan(np.radians(CAM.hfov_deg / 2))
    slant = DIST_M / np.cos(np.radians(GLIDE_DEG))
    assert near_right[0] - near_left[0] == pytest.approx(fx * RUNWAY.label_width_m / slant, rel=1e-3)


def test_left_offset_shifts_the_runway_right():
    assert project(left_m=50.0)[:, 0].mean() > project()[:, 0].mean() + 10.0


def test_above_the_glide_path_runway_moves_down_and_grows_taller():
    nominal, high = project(), project(above_m=60.0)
    assert high[:, 1].mean() > nominal[:, 1].mean()
    assert image_height(high) > image_height(nominal)


def test_right_roll_tilts_the_runway_the_other_way():
    # Right wing down: the scene appears to rotate anticlockwise, so the
    # near-right corner rises (smaller v) relative to the near-left corner.
    near_left, near_right, _, _ = project(roll_deg=10.0)
    assert near_right[1] < near_left[1]
