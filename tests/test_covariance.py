"""Pose covariance and Monte Carlo tests on a simple north-pointing runway."""

import numpy as np
import pytest

from chakora.eval.monte_carlo import Scene, run_point, run_sweep, true_pose
from chakora.pose.covariance import pose_covariance, pose_jacobian, project_corners
from chakora.pose.ippe import solve_runway_pose

W, H = 1920, 1080
FX = (W / 2) / np.tan(np.radians(25.0))
K = np.array([[FX, 0.0, W / 2], [0.0, FX, H / 2], [0.0, 0.0, 1.0]])
CORNERS = np.array([[-22.5, 0.0, 0.0], [22.5, 0.0, 0.0], [22.5, 3000.0, 0.0], [-22.5, 3000.0, 0.0]])
C3, S3 = np.cos(np.radians(3.0)), np.sin(np.radians(3.0))
# Optical axis 3 deg below the nose: camera z = body (cos3, 0, sin3), camera y = body (-sin3, 0, cos3).
R_BODY_CAM = np.array([[0.0, -S3, C3], [1.0, 0.0, 0.0], [0.0, C3, S3]])
SCENE = Scene(CORNERS, K, R_BODY_CAM, np.zeros(3))


def test_true_pose_is_on_the_glide_path_looking_at_the_threshold():
    pos, R_enu_body = true_pose(SCENE, 2000.0)
    np.testing.assert_allclose(pos, [0.0, -2000.0, 2000.0 * np.tan(np.radians(3.0))], atol=1e-9)
    np.testing.assert_allclose(R_enu_body @ R_enu_body.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(R_enu_body) == pytest.approx(1.0)
    px = project_corners(pos, R_enu_body, CORNERS, K, R_BODY_CAM)
    np.testing.assert_allclose((px[0] + px[1]) / 2, [W / 2, H / 2], atol=1e-6)


def test_lateral_offset_is_to_the_right():
    pos, _ = true_pose(SCENE, 1000.0, lateral_offset_m=40.0)
    assert pos[0] == pytest.approx(40.0)  # the runway points north, so right is east


def test_jacobian_shape_and_signs():
    pos, R = true_pose(SCENE, 1000.0)
    J = pose_jacobian(pos, R, CORNERS, K, R_BODY_CAM)
    assert J.shape == (8, 6)
    # Moving the aircraft east (right) moves every corner left in the image.
    assert (J[0::2, 0] < 0).all()
    # Moving the aircraft up moves the near corners down in the image.
    assert J[1, 2] > 0 and J[3, 2] > 0


def test_jacobian_predicts_a_small_move():
    pos, R = true_pose(SCENE, 1500.0)
    J = pose_jacobian(pos, R, CORNERS, K, R_BODY_CAM)
    d_pos = np.array([0.3, -0.5, 0.2])
    moved = project_corners(pos + d_pos, R, CORNERS, K, R_BODY_CAM).ravel()
    base = project_corners(pos, R, CORNERS, K, R_BODY_CAM).ravel()
    np.testing.assert_allclose(moved - base, J[:, :3] @ d_pos, atol=1e-3)


def test_covariance_is_symmetric_positive_definite():
    pos, R = true_pose(SCENE, 2000.0)
    cov = pose_covariance(pos, R, CORNERS, K, R_BODY_CAM)
    assert cov.shape == (6, 6)
    np.testing.assert_allclose(cov, cov.T, rtol=1e-6, atol=1e-12)
    assert (np.linalg.eigvalsh((cov + cov.T) / 2) > 0).all()


def test_covariance_scales_with_noise_variance():
    pos, R = true_pose(SCENE, 2000.0)
    one = pose_covariance(pos, R, CORNERS, K, R_BODY_CAM, sigma_px=1.0)
    two = pose_covariance(pos, R, CORNERS, K, R_BODY_CAM, sigma_px=2.0)
    np.testing.assert_allclose(two, 4.0 * one, rtol=1e-6)


def test_per_corner_sigma_matches_scalar_when_equal_and_grows_when_worse():
    pos, R = true_pose(SCENE, 2000.0)
    scalar = pose_covariance(pos, R, CORNERS, K, R_BODY_CAM, sigma_px=1.0)
    same = pose_covariance(pos, R, CORNERS, K, R_BODY_CAM, sigma_px=np.ones(4))
    np.testing.assert_allclose(same, scalar, rtol=1e-9)
    worse_far = pose_covariance(pos, R, CORNERS, K, R_BODY_CAM, sigma_px=np.array([1.0, 1.0, 3.0, 3.0]))
    assert (np.diag(worse_far) > np.diag(scalar)).all()


def test_range_is_the_weak_direction_and_grows_faster_than_distance():
    def sigmas(dist):
        pos, R = true_pose(SCENE, dist)
        return np.sqrt(np.diag(pose_covariance(pos, R, CORNERS, K, R_BODY_CAM))[:3])  # east, north, up

    near, far = sigmas(1000.0), sigmas(2000.0)
    assert near[1] > 5 * near[0] and near[1] > 5 * near[2]
    assert far[1] / near[1] > 3.0  # roughly distance squared


def test_bad_inputs_are_rejected():
    pos, R = true_pose(SCENE, 1000.0)
    with pytest.raises(ValueError, match="sigma_px"):
        pose_covariance(pos, R, CORNERS, K, R_BODY_CAM, sigma_px=0.0)
    past_the_far_end = np.array([0.0, 3500.0, 50.0])
    with pytest.raises(ValueError, match="behind the camera"):
        pose_jacobian(past_the_far_end, R, CORNERS, K, R_BODY_CAM)


def test_monte_carlo_spread_matches_predicted_covariance_within_20_percent():
    result = run_point(SCENE, 1000.0, 1.0, 600, np.random.default_rng(1))
    assert result.n_failed == 0 and result.n_wrong == 0
    assert result.rms_lateral_m == pytest.approx(result.pred_lateral_m, rel=0.2)
    assert result.rms_along_m == pytest.approx(result.pred_along_m, rel=0.2)
    assert result.rms_vertical_m == pytest.approx(result.pred_vertical_m, rel=0.2)


def test_tiny_noise_gives_tiny_errors():
    result = run_point(SCENE, 2000.0, 1e-4, 20, np.random.default_rng(0))
    assert result.rms_lateral_m < 0.01 and result.rms_along_m < 0.1
    assert result.rms_loc_deg < 1e-4 and result.rms_attitude_deg < 1e-3


def test_sweep_is_seeded_and_points_are_independent():
    a = run_sweep(SCENE, [1000.0, 2000.0], [1.0], n_trials=30, seed=7)
    b = run_sweep(SCENE, [1000.0, 2000.0], [1.0], n_trials=30, seed=7)
    assert [r.as_dict() for r in a] == [r.as_dict() for r in b]
    # Adding a noise level leaves the existing points unchanged.
    c = run_sweep(SCENE, [1000.0, 2000.0], [1.0, 2.0], n_trials=30, seed=7)
    assert c[0].as_dict() == a[0].as_dict() and c[2].as_dict() == a[1].as_dict()
    assert run_sweep(SCENE, [1000.0], [1.0], n_trials=30, seed=8)[0].rms_along_m != a[0].rms_along_m


def test_refinement_reduces_pose_noise_at_close_range():
    pos, R = true_pose(SCENE, 500.0)
    clean = project_corners(pos, R, CORNERS, K, R_BODY_CAM)
    rng = np.random.default_rng(3)
    errors = {True: [], False: []}
    for _ in range(200):
        noisy = clean + rng.normal(0.0, 1.0, clean.shape)
        for refine in (True, False):
            est = solve_runway_pose(noisy, CORNERS, K, R_BODY_CAM, refine=refine).estimate
            errors[refine].append(est.pos_enu - pos)
    rms = {k: np.sqrt(np.mean(np.square(v), axis=0)) for k, v in errors.items()}
    assert (rms[True] < 0.6 * rms[False]).all()
