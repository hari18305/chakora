"""Attitude-aided pose: the solver with a roll/pitch/yaw prior from the inertial sensors."""

import numpy as np
import pytest

from chakora.eval.monte_carlo import Scene, run_point, true_pose
from chakora.pose.aided import AttitudePrior, refine_with_attitude_prior
from chakora.pose.covariance import (
    pose_covariance,
    position_covariance_known_attitude,
    project_corners,
    rotation_from_vector,
)
from chakora.pose.ippe import solve_runway_pose

W, H = 1920, 1080
FX = (W / 2) / np.tan(np.radians(25.0))
K = np.array([[FX, 0.0, W / 2], [0.0, FX, H / 2], [0.0, 0.0, 1.0]])
CORNERS = np.array([[-22.5, 0.0, 0.0], [22.5, 0.0, 0.0], [22.5, 3000.0, 0.0], [-22.5, 3000.0, 0.0]])
C3, S3 = np.cos(np.radians(3.0)), np.sin(np.radians(3.0))
R_BODY_CAM = np.array([[0.0, -S3, C3], [1.0, 0.0, 0.0], [0.0, C3, S3]])
SCENE = Scene(CORNERS, K, R_BODY_CAM, np.zeros(3))
AHRS = (0.2, 0.2, 1.0)  # roll, pitch, yaw one-sigma, degrees


def noisy_corners(dist_m, rng, sigma_px=1.0):
    pos, R = true_pose(SCENE, dist_m)
    clean = project_corners(pos, R, CORNERS, K, R_BODY_CAM)
    return pos, R, clean + rng.normal(0.0, sigma_px, clean.shape)


def test_prior_validation():
    with pytest.raises(ValueError):
        AttitudePrior(np.eye(2), AHRS)
    with pytest.raises(ValueError):
        AttitudePrior(np.eye(3), (0.2, 0.0, 1.0))


def test_information_is_about_body_axes():
    # Aircraft heading north: body x (roll axis) is world north, body y (pitch axis) is world east.
    _, R = true_pose(SCENE, 1000.0)
    info = AttitudePrior(R, (0.1, 1.0, 10.0)).information_world
    north, east, up = np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
    assert north @ info @ north == pytest.approx(1.0 / np.radians(0.1) ** 2)
    assert east @ info @ east == pytest.approx(1.0 / np.radians(1.0) ** 2)
    assert up @ info @ up == pytest.approx(1.0 / np.radians(10.0) ** 2)


def test_clean_corners_and_exact_prior_return_the_truth():
    pos, R = true_pose(SCENE, 2000.0)
    clean = project_corners(pos, R, CORNERS, K, R_BODY_CAM)
    result = solve_runway_pose(clean, CORNERS, K, R_BODY_CAM, attitude_prior=AttitudePrior(R, AHRS))
    np.testing.assert_allclose(result.estimate.pos_enu, pos, atol=1e-3)
    np.testing.assert_allclose(result.estimate.R_enu_body, R, atol=1e-8)
    assert result.estimate.reproj_rms_px < 1e-4


def test_a_very_loose_prior_changes_nothing():
    pos, R, px = noisy_corners(1500.0, np.random.default_rng(0))
    plain = solve_runway_pose(px, CORNERS, K, R_BODY_CAM).estimate
    loose = solve_runway_pose(px, CORNERS, K, R_BODY_CAM, attitude_prior=AttitudePrior(R, (60.0, 60.0, 60.0))).estimate
    np.testing.assert_allclose(loose.pos_enu, plain.pos_enu, atol=0.05)
    np.testing.assert_allclose(loose.cov, plain.cov, rtol=0.02)


def test_a_tight_prior_pins_the_attitude():
    pos, R, px = noisy_corners(2000.0, np.random.default_rng(1), sigma_px=2.0)
    est = solve_runway_pose(px, CORNERS, K, R_BODY_CAM, sigma_px=2.0,
                            attitude_prior=AttitudePrior(R, (1e-4, 1e-4, 1e-4))).estimate
    np.testing.assert_allclose(est.R_enu_body, R, atol=1e-5)


def test_prior_cuts_lateral_and_vertical_error():
    rng = np.random.default_rng(2)
    errors = {"plain": [], "aided": []}
    for _ in range(150):
        pos, R, px = noisy_corners(2000.0, rng)
        measured = R @ rotation_from_vector(rng.normal(0.0, np.radians(AHRS)))
        errors["plain"].append(solve_runway_pose(px, CORNERS, K, R_BODY_CAM).estimate.pos_enu - pos)
        errors["aided"].append(
            solve_runway_pose(px, CORNERS, K, R_BODY_CAM, attitude_prior=AttitudePrior(measured, AHRS)).estimate.pos_enu
            - pos
        )
    rms = {k: np.sqrt(np.mean(np.square(v), axis=0)) for k, v in errors.items()}  # east, north, up
    assert rms["aided"][0] < 0.7 * rms["plain"][0]  # lateral
    assert rms["aided"][1] < 1.1 * rms["plain"][1]  # range is not made worse


def test_covariance_shrinks_with_a_prior_and_is_reported():
    pos, R, px = noisy_corners(2000.0, np.random.default_rng(3))
    plain = solve_runway_pose(px, CORNERS, K, R_BODY_CAM).estimate
    aided = solve_runway_pose(px, CORNERS, K, R_BODY_CAM, attitude_prior=AttitudePrior(R, AHRS)).estimate
    for est in (plain, aided):
        assert est.cov.shape == (6, 6)
        assert (np.linalg.eigvalsh((est.cov + est.cov.T) / 2) > 0).all()
    assert (np.diag(aided.cov) < np.diag(plain.cov)).all()


def test_reported_covariance_scales_with_sigma_px():
    pos, R, px = noisy_corners(1000.0, np.random.default_rng(4))
    one = solve_runway_pose(px, CORNERS, K, R_BODY_CAM, sigma_px=1.0).estimate.cov
    three = solve_runway_pose(px, CORNERS, K, R_BODY_CAM, sigma_px=3.0).estimate.cov
    np.testing.assert_allclose(three, 9.0 * one, rtol=1e-6)


def test_aided_monte_carlo_matches_its_predicted_covariance():
    result = run_point(SCENE, 1500.0, 1.0, 250, np.random.default_rng(5), attitude_sigma_deg=AHRS)
    assert result.attitude_sigma_deg == AHRS
    assert result.n_failed == 0
    assert result.rms_lateral_m == pytest.approx(result.pred_lateral_m, rel=0.2)
    assert result.rms_along_m == pytest.approx(result.pred_along_m, rel=0.2)
    assert result.rms_vertical_m == pytest.approx(result.pred_vertical_m, rel=0.2)


def test_known_attitude_bound_sits_below_the_full_covariance():
    pos, R = true_pose(SCENE, 2000.0)
    full = np.sqrt(np.diag(pose_covariance(pos, R, CORNERS, K, R_BODY_CAM))[:3])
    bound = np.sqrt(np.diag(position_covariance_known_attitude(pos, R, CORNERS, K, R_BODY_CAM)))
    assert (bound < full).all()
    # The small-angle budget: lateral error about distance * sigma / fx when attitude is known.
    assert bound[0] == pytest.approx(2000.0 / FX, rel=0.5)


def test_refine_rejects_a_start_behind_the_runway():
    pos, R = true_pose(SCENE, 1000.0)
    clean = project_corners(pos, R, CORNERS, K, R_BODY_CAM)
    with pytest.raises(ValueError, match="behind the camera"):
        refine_with_attitude_prior(np.array([0.0, 3500.0, 50.0]), R, clean, CORNERS, K, R_BODY_CAM, None,
                                   AttitudePrior(R, AHRS))
