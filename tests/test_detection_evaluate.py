from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from chakora.config import load_camera, load_runway
from chakora.detection.evaluate import (
    PoseResult,
    band_index,
    confidence_threshold,
    detection_rates,
    error_table,
    frame_confidence,
    pose_error,
    pose_table,
    worst_frames,
)
from chakora.eval.monte_carlo import Scene, true_pose
from chakora.geometry.camera import intrinsics_from_fov
from chakora.geometry.frames import rotation_camera_to_body
from chakora.geometry.runway import runway_corners_enu
from chakora.pose.covariance import project_corners
from chakora.pose.guidance import ApproachGeometry

REPO = Path(__file__).resolve().parents[1]


def test_band_index():
    np.testing.assert_array_equal(band_index([0, 999, 1000, 3999, 4000, 7999, 8000]), [0, 0, 1, 2, 3, 3, -1])


def test_error_table_groups_by_condition_and_band():
    errors = np.array([[1.0] * 4, [3.0] * 4, [10.0] * 4])
    table = error_table(errors, np.array([500.0, 1500.0, 5000.0]), np.array(["day", "day", "fog"]))
    assert set(table) == {"all", "day", "fog"}
    assert table["day"]["0-1 km"]["median_px"] == 1.0
    assert table["day"]["1-2 km"]["median_px"] == 3.0
    assert table["day"]["4-8 km"] == {"n_corners": 0}
    assert table["all"]["all"]["n_corners"] == 12


def test_threshold_and_rates():
    peaks = np.array([[0.9, 0.5, 0.8, 0.7], [0.2, 0.9, 0.9, 0.9]])
    np.testing.assert_allclose(frame_confidence(peaks), [0.5, 0.2])
    val = np.linspace(0.0, 1.0, 101)
    assert confidence_threshold(val, keep_frac=0.95) == pytest.approx(0.05)
    rates = detection_rates(np.array([0.5, 0.6, 0.01]), np.array([0.01, 0.9]), 0.05)
    assert rates["detection_rate"] == pytest.approx(2 / 3)
    assert rates["false_detection_rate"] == pytest.approx(0.5)


@pytest.fixture
def approach():
    runway = load_runway(REPO / "configs" / "runway_votv.yaml")
    cam = load_camera(REPO / "configs" / "camera.yaml")
    scene = Scene(runway_corners_enu(runway), intrinsics_from_fov(cam.width_px, cam.height_px, cam.hfov_deg),
                  rotation_camera_to_body(cam.mount_pitch_deg, cam.mount_yaw_deg), cam.offset_body)
    pos, R = true_pose(scene, 2000.0, lateral_offset_m=10.0)
    record = SimpleNamespace(pos_enu=pos, R_enu_body=R, K=scene.K, R_body_cam=scene.R_body_cam,
                             cam_offset_body=scene.cam_offset_body)
    corners = project_corners(pos, R, scene.corners_enu, scene.K, scene.R_body_cam, scene.cam_offset_body)
    return record, corners, scene.corners_enu, ApproachGeometry.from_corners(scene.corners_enu)


def test_exact_corners_give_no_guidance_error(approach):
    record, corners, corners_enu, geom = approach
    r = pose_error(corners, record, corners_enu, geom)
    assert r.ok
    assert abs(r.loc_err_deg) < 1e-6 and abs(r.gs_err_deg) < 1e-6 and abs(r.lateral_err_m) < 1e-4


def test_shifted_corners_give_a_localizer_error_and_the_reference_helps(approach):
    record, corners, corners_enu, geom = approach
    noisy = corners + np.random.default_rng(1).normal(0.0, 2.0, corners.shape)
    alone = pose_error(noisy, record, corners_enu, geom, sigma_px=2.0)
    aided = pose_error(noisy, record, corners_enu, geom, sigma_px=2.0, attitude_sigma_deg=(0.01, 0.01, 0.05))
    assert alone.ok and aided.ok
    assert abs(alone.lateral_err_m) > 0.0
    assert abs(aided.lateral_err_m) < abs(alone.lateral_err_m)


def test_unsolvable_corners_count_as_failed(approach):
    record, _, corners_enu, geom = approach
    r = pose_error(np.full((4, 2), np.nan), record, corners_enu, geom)
    assert not r.ok
    table = pose_table([r, PoseResult(True, 0.1, 0.0, 1.0, 0.0, 0.0)], np.array([500.0, 1500.0]))
    assert table["all"]["failed"] == 1 and table["all"]["n"] == 2
    assert table["1-2 km"]["rms_loc_err_deg"] == pytest.approx(0.1)
    assert np.isnan(table["0-1 km"]["rms_loc_err_deg"])


def test_worst_frames_orders_by_largest_corner():
    errors = np.array([[1, 1, 1, 9], [5, 5, 5, 5], [0, 0, 0, 20]], dtype=float)
    np.testing.assert_array_equal(worst_frames(errors, 2), [2, 0])
