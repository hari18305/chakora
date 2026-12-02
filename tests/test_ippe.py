"""IPPE pose tests on synthetic corners.

Ground truth here is built with plain numpy and cv2.projectPoints, so these
tests do not depend on the hand-written geometry core.
"""

import cv2
import numpy as np
import pytest

from chakora.pose.ippe import (
    PoseError,
    aircraft_pose_from_camera,
    reprojection_rms,
    solve_camera_poses,
    solve_runway_pose,
)

W, H = 1920, 1080
FX = (W / 2) / np.tan(np.radians(25.0))
K = np.array([[FX, 0.0, W / 2], [0.0, FX, H / 2], [0.0, 0.0, 1.0]])

# A 45 m x 3000 m runway along +north, near edge centred on the origin.
CORNERS = np.array([[-22.5, 0.0, 0.0], [22.5, 0.0, 0.0], [22.5, 3000.0, 0.0], [-22.5, 3000.0, 0.0]])

R_BODY_CAM_ZERO = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def rot(axis, deg):
    return cv2.Rodrigues(np.asarray(axis, dtype=np.float64) * np.radians(deg))[0]


def body_to_enu(roll, pitch, heading):
    """Independent reference: ZYX heading-pitch-roll in NED, then NED -> ENU."""
    ned_to_enu = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    return ned_to_enu @ rot([0, 0, 1], heading) @ rot([0, 1, 0], pitch) @ rot([1, 0, 0], roll)


def render(pos_enu, R_enu_body, R_body_cam=R_BODY_CAM_ZERO, offset=None):
    """Corner pixels for an aircraft state, via cv2.projectPoints."""
    offset = np.zeros(3) if offset is None else offset
    R_cam_world = (R_enu_body @ R_body_cam).T
    cam_pos = pos_enu + R_enu_body @ offset
    tvec = -R_cam_world @ cam_pos
    px, _ = cv2.projectPoints(CORNERS.reshape(-1, 1, 3), cv2.Rodrigues(R_cam_world)[0], tvec, K, None)
    return px.reshape(4, 2)


def on_glide_path(dist_m, lateral_m=0.0, glide_deg=3.0):
    return np.array([lateral_m, -dist_m, dist_m * np.tan(np.radians(glide_deg))])


def rotation_error(Ra, Rb):
    """Largest element difference between two rotation matrices (about the angle between them, in radians)."""
    return float(np.abs(Ra - Rb).max())


@pytest.mark.parametrize("dist_m", [200.0, 1000.0, 2000.0, 4000.0, 8000.0])
@pytest.mark.parametrize("lateral_m, roll, pitch, heading", [
    (0.0, 0.0, -3.0, 0.0),
    (60.0, 8.0, -1.0, -6.0),
    (-120.0, -10.0, -5.0, 9.0),
])
def test_zero_noise_pose_matches_truth(dist_m, lateral_m, roll, pitch, heading):
    pos = on_glide_path(dist_m, lateral_m)
    R_enu_body = body_to_enu(roll, pitch, heading)
    result = solve_runway_pose(render(pos, R_enu_body), CORNERS, K, R_BODY_CAM_ZERO)

    assert result.estimate.method == "ippe"
    assert result.estimate.reproj_rms_px < 1e-6
    np.testing.assert_allclose(result.estimate.pos_enu, pos, atol=1e-4 * max(1.0, dist_m / 1000.0))
    assert rotation_error(result.estimate.R_enu_body, R_enu_body) < 1e-9


def test_mount_tilt_and_offset_are_undone():
    R_body_cam = rot([0, 1, 0], -3.0) @ R_BODY_CAM_ZERO  # camera tilted 3 deg about the wing axis
    offset = np.array([1.5, 0.2, -0.4])
    pos = on_glide_path(1500.0, 30.0)
    R_enu_body = body_to_enu(5.0, -2.0, 4.0)

    px = render(pos, R_enu_body, R_body_cam, offset)
    result = solve_runway_pose(px, CORNERS, K, R_body_cam, offset, t=7.5)

    assert result.estimate.t == 7.5
    np.testing.assert_allclose(result.estimate.pos_enu, pos, atol=1e-4)
    assert rotation_error(result.estimate.R_enu_body, R_enu_body) < 1e-9
    # The camera itself sits at the offset from the aircraft reference point.
    np.testing.assert_allclose(result.camera.position, pos + R_enu_body @ offset, atol=1e-4)


def test_aircraft_pose_from_camera_inverts_the_mount():
    R_enu_body = body_to_enu(12.0, -4.0, 30.0)
    R_body_cam = rot([0, 0, 1], 5.0) @ rot([0, 1, 0], -3.0) @ R_BODY_CAM_ZERO
    offset = np.array([2.0, -0.3, 0.5])
    pos = np.array([40.0, -900.0, 60.0])

    R_cam_world = (R_enu_body @ R_body_cam).T
    t_cam_world = -R_cam_world @ (pos + R_enu_body @ offset)
    got_pos, got_R = aircraft_pose_from_camera(R_cam_world, t_cam_world, R_body_cam, offset)

    np.testing.assert_allclose(got_pos, pos, atol=1e-9)
    np.testing.assert_allclose(got_R, R_enu_body, atol=1e-12)


def test_chosen_pose_is_above_the_runway_and_candidates_are_sorted():
    pos = on_glide_path(2000.0)
    candidates = solve_camera_poses(render(pos, body_to_enu(0.0, -3.0, 0.0)), CORNERS, K)
    assert 1 <= len(candidates) <= 2
    assert candidates[0].plausible
    assert candidates[0].position[2] > 0.0
    keys = [(not c.plausible, c.reproj_rms_px) for c in candidates]
    assert keys == sorted(keys)


def test_pixel_noise_hurts_range_far_more_than_lateral_or_height():
    # 1 px corner noise at 2 km. Range is the weak direction (BUILD_PLAN section 2);
    # the bounds are loose order-of-magnitude checks, the Monte Carlo gives the real curves.
    rng = np.random.default_rng(0)
    pos = on_glide_path(2000.0)
    px = render(pos, body_to_enu(0.0, -3.0, 0.0))
    errors = []
    for _ in range(200):
        est = solve_runway_pose(px + rng.normal(0.0, 1.0, px.shape), CORNERS, K, R_BODY_CAM_ZERO).estimate
        errors.append(est.pos_enu - pos)
    rms = np.sqrt(np.mean(np.square(errors), axis=0))  # east (lateral), north (range), up
    print("rms east/north/up [m]:", rms)
    assert 0.1 < rms[0] < 20.0
    assert 5.0 < rms[1] < 300.0
    assert rms[1] > 3.0 * rms[0]
    assert rms[1] > 3.0 * rms[2]


def test_ambiguity_ratio_is_small_for_a_clean_close_view():
    result = solve_runway_pose(render(on_glide_path(500.0), body_to_enu(0.0, -3.0, 0.0)), CORNERS, K, R_BODY_CAM_ZERO)
    assert 0.0 <= result.ambiguity_ratio < 0.01


def test_reprojection_rms_reports_a_known_offset():
    pos = on_glide_path(1000.0)
    R_enu_body = body_to_enu(0.0, -3.0, 0.0)
    px = render(pos, R_enu_body)
    R_cam_world = (R_enu_body @ R_BODY_CAM_ZERO).T
    t_cam_world = -R_cam_world @ pos
    assert reprojection_rms(px, CORNERS, R_cam_world, t_cam_world, K) == pytest.approx(0.0, abs=1e-6)
    assert reprojection_rms(px + [3.0, 4.0], CORNERS, R_cam_world, t_cam_world, K) == pytest.approx(5.0, abs=1e-6)


def test_bad_shapes_are_rejected():
    with pytest.raises(ValueError, match="corners_px"):
        solve_camera_poses(np.zeros((3, 2)), CORNERS, K)
    with pytest.raises(ValueError, match="corners_world"):
        solve_camera_poses(np.zeros((4, 2)), CORNERS[:, :2], K)


def test_non_finite_corners_raise_pose_error():
    px = render(on_glide_path(1000.0), body_to_enu(0.0, -3.0, 0.0))
    px[2, 0] = np.nan
    with pytest.raises(PoseError):
        solve_runway_pose(px, CORNERS, K, R_BODY_CAM_ZERO)


def test_a_view_from_under_the_runway_never_yields_a_pose_below_it():
    # Corners as seen from below the runway plane. The solver must either refuse
    # or return a candidate above the plane; it must not report the true,
    # impossible pose.
    pos = np.array([0.0, -1000.0, -52.0])
    px = render(pos, body_to_enu(0.0, 3.0, 0.0))  # nose up, looking at the threshold from below
    try:
        result = solve_runway_pose(px, CORNERS, K, R_BODY_CAM_ZERO)
    except PoseError:
        return
    assert result.camera.position[2] > 0.0
    assert any(not c.plausible for c in result.candidates)


@pytest.mark.parametrize("dist_m", [500.0, 2000.0, 6000.0])
def test_a_slightly_twisted_runway_still_solves_exactly(dist_m):
    # Real corners carry the scenery's ground heights and are not quite coplanar (VOTV: +-3.7 cm
    # off the best-fit plane, with the far end 1.3 m lower). Plain IPPE returns no solution for
    # those; the solver must still recover the pose exactly from exact pixels.
    twisted = CORNERS + np.array([[0, 0, -0.04], [0, 0, 0.04], [0, 0, -1.3], [0, 0, -1.2]])
    pos, R = on_glide_path(dist_m, lateral_m=12.0), body_to_enu(2.0, -3.0, 1.0)
    R_cam_world = (R @ R_BODY_CAM_ZERO).T
    px, _ = cv2.projectPoints(twisted.reshape(-1, 1, 3), cv2.Rodrigues(R_cam_world)[0], -R_cam_world @ pos, K, None)

    n, *_ = cv2.solvePnPGeneric(twisted.reshape(-1, 1, 3), px, K, None, flags=cv2.SOLVEPNP_IPPE)
    assert n == 0  # the OpenCV behaviour this guards against

    est = solve_runway_pose(px.reshape(4, 2), twisted, K, R_BODY_CAM_ZERO).estimate
    np.testing.assert_allclose(est.pos_enu, pos, atol=1e-3 * dist_m / 1000)
    assert rotation_error(est.R_enu_body, R) < 1e-6
    assert est.reproj_rms_px < 1e-4  # Levenberg-Marquardt stopping tolerance
