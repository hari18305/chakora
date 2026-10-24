"""Projection specs. Skipped until geometry/camera.py is implemented by hand."""

import numpy as np
import pytest

from chakora.geometry import camera

try:
    camera.intrinsics_from_fov(640, 480, 60.0)
    IMPLEMENTED = True
except NotImplementedError:
    IMPLEMENTED = False

pytestmark = pytest.mark.skipif(not IMPLEMENTED, reason="camera.py not implemented yet")


def test_point_straight_ahead_lands_at_centre():
    K = camera.intrinsics_from_fov(640, 480, 60.0)
    pts = np.array([[0.0, 0.0, 100.0]])  # world frame == camera frame here
    px, ok = camera.project_points(pts, np.eye(3), np.zeros(3), K)
    assert ok[0]
    np.testing.assert_allclose(px[0], [320.0, 240.0], atol=1e-9)


def test_hfov_edge_maps_to_image_edge():
    K = camera.intrinsics_from_fov(640, 480, 90.0)
    pts = np.array([[100.0, 0.0, 100.0]])  # 45 deg right of the optical axis
    px, _ = camera.project_points(pts, np.eye(3), np.zeros(3), K)
    np.testing.assert_allclose(px[0, 0], 640.0, atol=1e-9)


def test_point_behind_camera_is_flagged():
    K = camera.intrinsics_from_fov(640, 480, 60.0)
    _, ok = camera.project_points(np.array([[0.0, 0.0, -10.0]]), np.eye(3), np.zeros(3), K)
    assert not ok[0]
