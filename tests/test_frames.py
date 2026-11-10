"""Frame conversion specs. Skipped until geometry/frames.py is implemented by hand.

Axes (see the frames.py docstring): ENU world (x east, y north, z up), body
(x forward, y right wing, z down), camera (x right, y down, z forward).
"""

import numpy as np
import pymap3d
import pytest

from chakora.geometry import frames

try:
    frames.rotation_body_to_enu(0.0, 0.0, 0.0)
    frames.rotation_camera_to_body()
    frames.geodetic_to_enu(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    IMPLEMENTED = True
except NotImplementedError:
    IMPLEMENTED = False

pytestmark = pytest.mark.skipif(not IMPLEMENTED, reason="frames.py not implemented yet")

EAST, NORTH, UP = np.eye(3)
FWD, RIGHT, DOWN = np.eye(3)  # body axes
S10, C10 = np.sin(np.radians(10.0)), np.cos(np.radians(10.0))


def assert_rotation(R):
    assert R.shape == (3, 3)
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-12)


# --- geodetic_to_enu ---------------------------------------------------------

REF = (8.4895, 76.9130, 4.0)  # near the VOTV runway 14 threshold


def test_reference_point_is_the_origin():
    np.testing.assert_allclose(frames.geodetic_to_enu(*REF, *REF), np.zeros(3), atol=1e-9)


@pytest.mark.parametrize("dlat, dlon, dalt", [
    (0.01, 0.0, 0.0),
    (0.0, 0.01, 0.0),
    (0.0, 0.0, 300.0),
    (-0.03, 0.04, 500.0),
    (0.07, -0.06, 1200.0),  # about 10 km out
])
def test_matches_pymap3d_to_a_millimetre(dlat, dlon, dalt):
    lat, lon, alt = REF[0] + dlat, REF[1] + dlon, REF[2] + dalt
    got = frames.geodetic_to_enu(lat, lon, alt, *REF)
    want = np.array(pymap3d.geodetic2enu(lat, lon, alt, *REF))
    assert got.shape == (3,)
    np.testing.assert_allclose(got, want, atol=1e-3)


def test_axis_signs():
    assert frames.geodetic_to_enu(REF[0], REF[1] + 0.001, REF[2], *REF)[0] > 100  # east
    assert frames.geodetic_to_enu(REF[0] + 0.001, REF[1], REF[2], *REF)[1] > 100  # north
    assert frames.geodetic_to_enu(REF[0], REF[1], REF[2] + 50.0, *REF)[2] == pytest.approx(50.0, abs=1e-6)


# --- rotation_body_to_enu ----------------------------------------------------

@pytest.mark.parametrize("rph", [(0, 0, 0), (10, -5, 136), (-25, 12, 359), (40, 30, -70), (0, 0, 180)])
def test_body_to_enu_is_a_rotation(rph):
    assert_rotation(frames.rotation_body_to_enu(*rph))


def test_level_heading_north():
    R = frames.rotation_body_to_enu(0.0, 0.0, 0.0)
    np.testing.assert_allclose(R @ FWD, NORTH, atol=1e-12)
    np.testing.assert_allclose(R @ RIGHT, EAST, atol=1e-12)
    np.testing.assert_allclose(R @ DOWN, -UP, atol=1e-12)


def test_heading_is_clockwise_from_north():
    R = frames.rotation_body_to_enu(0.0, 0.0, 90.0)
    np.testing.assert_allclose(R @ FWD, EAST, atol=1e-12)
    np.testing.assert_allclose(R @ RIGHT, -NORTH, atol=1e-12)


def test_positive_pitch_is_nose_up():
    R = frames.rotation_body_to_enu(0.0, 10.0, 0.0)
    np.testing.assert_allclose(R @ FWD, [0.0, C10, S10], atol=1e-12)
    np.testing.assert_allclose(R @ RIGHT, EAST, atol=1e-12)  # pitch turns about the wing axis


def test_positive_roll_is_right_wing_down():
    R = frames.rotation_body_to_enu(10.0, 0.0, 0.0)
    np.testing.assert_allclose(R @ RIGHT, [C10, 0.0, -S10], atol=1e-12)
    np.testing.assert_allclose(R @ FWD, NORTH, atol=1e-12)  # roll turns about the nose axis


def test_zyx_order_heading_then_pitch_then_roll():
    # Heading 90, pitch 10, roll 10: the nose depends only on heading and pitch,
    # and the roll is applied last, about the already pitched nose axis.
    R = frames.rotation_body_to_enu(10.0, 10.0, 90.0)
    np.testing.assert_allclose(R @ FWD, [C10, 0.0, S10], atol=1e-12)
    # Right wing: starts pointing south, then dips by the roll angle.
    np.testing.assert_allclose(R @ RIGHT, [S10 * S10, -C10, -S10 * C10], atol=1e-12)


# --- rotation_camera_to_body -------------------------------------------------

CAM_X, CAM_Y, CAM_Z = np.eye(3)


@pytest.mark.parametrize("pitch, yaw", [(0, 0), (-3, 0), (10, 0), (0, 15), (-5, -8)])
def test_camera_to_body_is_a_rotation(pitch, yaw):
    assert_rotation(frames.rotation_camera_to_body(pitch, yaw))


def test_zero_mount_axes():
    R = frames.rotation_camera_to_body()
    np.testing.assert_allclose(R @ CAM_Z, FWD, atol=1e-12)    # optical axis along the nose
    np.testing.assert_allclose(R @ CAM_X, RIGHT, atol=1e-12)  # image right is the right wing
    np.testing.assert_allclose(R @ CAM_Y, DOWN, atol=1e-12)   # image down is body down


def test_positive_camera_pitch_tilts_up():
    R = frames.rotation_camera_to_body(cam_pitch_deg=10.0)
    np.testing.assert_allclose(R @ CAM_Z, [C10, 0.0, -S10], atol=1e-12)  # body z is down
    np.testing.assert_allclose(R @ CAM_X, RIGHT, atol=1e-12)


def test_positive_camera_yaw_pans_right():
    R = frames.rotation_camera_to_body(cam_yaw_deg=10.0)
    np.testing.assert_allclose(R @ CAM_Z, [C10, S10, 0.0], atol=1e-12)
    np.testing.assert_allclose(R @ CAM_Y, DOWN, atol=1e-12)
