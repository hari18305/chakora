"""More camera specs: intrinsics, batches, and camera_pose_from_aircraft.

Skipped until geometry/camera.py is implemented by hand. Rotations are written
out as literals so these do not depend on frames.py.
"""

import numpy as np
import pytest

from chakora.geometry import camera

try:
    camera.intrinsics_from_fov(640, 480, 60.0)
    camera.project_points(np.zeros((1, 3)), np.eye(3), np.array([0.0, 0.0, 1.0]), np.eye(3))
    camera.camera_pose_from_aircraft(np.zeros(3), np.eye(3), np.eye(3))
    IMPLEMENTED = True
except NotImplementedError:
    IMPLEMENTED = False

pytestmark = pytest.mark.skipif(not IMPLEMENTED, reason="camera.py not implemented yet")

R_ENU_BODY_NORTH = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])  # level, heading north
R_BODY_CAM_ZERO = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])    # optical axis along the nose


def test_intrinsics_for_the_project_camera():
    K = camera.intrinsics_from_fov(1920, 1080, 50.0)
    fx = 960.0 / np.tan(np.radians(25.0))  # about 2059 px
    np.testing.assert_allclose(K, [[fx, 0, 960], [0, fx, 540], [0, 0, 1]], atol=1e-9)


def test_projects_many_points_at_once():
    K = camera.intrinsics_from_fov(640, 480, 60.0)
    pts = np.array([[0.0, 0.0, 50.0], [1.0, 2.0, 10.0], [0.0, 0.0, -5.0]])
    px, ok = camera.project_points(pts, np.eye(3), np.zeros(3), K)
    assert px.shape == (3, 2) and ok.shape == (3,)
    assert ok.tolist() == [True, True, False]
    fx = K[0, 0]
    np.testing.assert_allclose(px[1], [320 + fx * 0.1, 240 + fx * 0.2], atol=1e-9)  # right and down


def test_translation_moves_the_world_origin():
    K = camera.intrinsics_from_fov(640, 480, 60.0)
    # World origin sits 20 m ahead of the camera: t is the origin in camera axes.
    px, ok = camera.project_points(np.zeros((1, 3)), np.eye(3), np.array([0.0, 0.0, 20.0]), K)
    assert ok[0]
    np.testing.assert_allclose(px[0], [320.0, 240.0], atol=1e-9)


def test_camera_pose_looking_north():
    K = camera.intrinsics_from_fov(640, 480, 60.0)
    pos = np.array([10.0, -500.0, 100.0])
    R, t = camera.camera_pose_from_aircraft(pos, R_ENU_BODY_NORTH, R_BODY_CAM_ZERO)
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(R @ pos + t, np.zeros(3), atol=1e-9)  # the camera is its own origin

    world = np.array([
        pos + [0.0, 200.0, 0.0],   # dead ahead
        pos + [20.0, 200.0, 0.0],  # ahead and to the east: right of centre
        pos + [0.0, 200.0, 20.0],  # ahead and higher: above centre
        pos - [0.0, 200.0, 0.0],   # behind
    ])
    px, ok = camera.project_points(world, R, t, K)
    assert ok.tolist() == [True, True, True, False]
    np.testing.assert_allclose(px[0], [320.0, 240.0], atol=1e-9)
    assert px[1, 0] > 320.0 and px[1, 1] == pytest.approx(240.0)
    assert px[2, 1] < 240.0 and px[2, 0] == pytest.approx(320.0)


def test_camera_offset_is_in_body_axes():
    pos = np.array([10.0, -500.0, 100.0])
    offset = np.array([2.0, 0.5, 1.0])  # forward, right, down
    R, t = camera.camera_pose_from_aircraft(pos, R_ENU_BODY_NORTH, R_BODY_CAM_ZERO, offset)
    cam_pos = -R.T @ t
    np.testing.assert_allclose(cam_pos, pos + [0.5, 2.0, -1.0], atol=1e-9)  # east, north, up


def test_no_offset_matches_zero_offset():
    pos = np.array([1.0, 2.0, 3.0])
    a = camera.camera_pose_from_aircraft(pos, R_ENU_BODY_NORTH, R_BODY_CAM_ZERO)
    b = camera.camera_pose_from_aircraft(pos, R_ENU_BODY_NORTH, R_BODY_CAM_ZERO, np.zeros(3))
    np.testing.assert_allclose(a[0], b[0])
    np.testing.assert_allclose(a[1], b[1])
