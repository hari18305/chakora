import numpy as np
import pytest

from chakora.pose.guidance import ApproachGeometry, compute_guidance

TAN3 = np.tan(np.radians(3.0))

# Runway along +north from the origin, 3000 m long: the pilot's right is +east.
NORTH = ApproachGeometry(threshold_enu=np.zeros(3), axis_enu=np.array([0.0, 1.0, 0.0]), loc_origin_along_m=3000.0)


def test_on_centreline_and_glide_path_is_all_zero():
    g = compute_guidance(np.array([0.0, -2000.0, 2000.0 * TAN3]), NORTH, t=4.0)
    assert g.t == 4.0
    assert g.loc_dev_deg == pytest.approx(0.0, abs=1e-12)
    assert g.gs_dev_deg == pytest.approx(0.0, abs=1e-9)
    assert g.lateral_m == pytest.approx(0.0, abs=1e-12)
    assert g.vertical_m == pytest.approx(0.0, abs=1e-9)
    assert g.dist_to_thr_m == pytest.approx(2000.0)
    assert g.height_agl_m == pytest.approx(2000.0 * TAN3)


def test_right_of_centreline_is_positive():
    g = compute_guidance(np.array([50.0, -2000.0, 2000.0 * TAN3]), NORTH)
    assert g.lateral_m == pytest.approx(50.0)
    assert g.loc_dev_deg == pytest.approx(np.degrees(np.arctan2(50.0, 5000.0)))  # localizer at the far end
    assert g.gs_dev_deg == pytest.approx(0.0, abs=1e-9)  # lateral offset does not disturb the glideslope


def test_left_of_centreline_is_negative():
    g = compute_guidance(np.array([-50.0, -2000.0, 100.0]), NORTH)
    assert g.lateral_m == pytest.approx(-50.0)
    assert g.loc_dev_deg < 0.0


def test_above_glide_path_is_positive():
    height = 2000.0 * np.tan(np.radians(3.5))
    g = compute_guidance(np.array([0.0, -2000.0, height]), NORTH)
    assert g.gs_dev_deg == pytest.approx(0.5)
    assert g.vertical_m == pytest.approx(height - 2000.0 * TAN3)


def test_below_glide_path_is_negative():
    g = compute_guidance(np.array([0.0, -2000.0, 2000.0 * TAN3 - 20.0]), NORTH)
    assert g.vertical_m == pytest.approx(-20.0)
    assert g.gs_dev_deg < 0.0


def test_same_metres_give_larger_angles_closer_in():
    far = compute_guidance(np.array([20.0, -4000.0, 4000.0 * TAN3 + 10.0]), NORTH)
    near = compute_guidance(np.array([20.0, -500.0, 500.0 * TAN3 + 10.0]), NORTH)
    assert near.loc_dev_deg > far.loc_dev_deg > 0.0
    assert near.gs_dev_deg > far.gs_dev_deg > 0.0


def test_glideslope_origin_past_the_threshold():
    geom = ApproachGeometry(np.zeros(3), np.array([0.0, 1.0, 0.0]), loc_origin_along_m=3000.0, gs_origin_along_m=300.0)
    over_threshold = compute_guidance(np.array([0.0, 0.0, 300.0 * TAN3]), geom)
    assert over_threshold.gs_dev_deg == pytest.approx(0.0, abs=1e-9)
    assert over_threshold.height_agl_m == pytest.approx(15.72, abs=0.01)  # threshold crossing height
    assert over_threshold.dist_to_thr_m == pytest.approx(0.0)


def test_runway_14_right_is_south_west():
    h = np.radians(136.0)
    axis = np.array([np.sin(h), np.cos(h), 0.0])
    geom = ApproachGeometry(np.zeros(3), axis, loc_origin_along_m=2992.0)
    # Landing south-east, the pilot's right is toward 226 deg: west and south.
    assert geom.right_enu[0] < 0.0 and geom.right_enu[1] < 0.0
    pos = -1000.0 * axis + 30.0 * geom.right_enu + np.array([0.0, 0.0, 1000.0 * TAN3])
    g = compute_guidance(pos, geom)
    assert g.lateral_m == pytest.approx(30.0)
    assert g.dist_to_thr_m == pytest.approx(1000.0)
    assert g.gs_dev_deg == pytest.approx(0.0, abs=1e-9)


def test_threshold_not_at_the_origin():
    thr = np.array([100.0, 200.0, 5.0])
    geom = ApproachGeometry(thr, np.array([0.0, 1.0, 0.0]), loc_origin_along_m=3000.0)
    g = compute_guidance(thr + [10.0, -1000.0, 1000.0 * TAN3], geom)
    assert g.lateral_m == pytest.approx(10.0)
    assert g.dist_to_thr_m == pytest.approx(1000.0)
    assert g.vertical_m == pytest.approx(0.0, abs=1e-9)


def test_from_corners_puts_the_localizer_at_the_far_edge():
    corners = np.array([[-22.5, 0.0, 0.0], [22.5, 0.0, 0.0], [22.5, 3000.0, 0.0], [-22.5, 3000.0, 0.0]])
    geom = ApproachGeometry.from_corners(corners)
    np.testing.assert_allclose(geom.threshold_enu, np.zeros(3), atol=1e-12)
    np.testing.assert_allclose(geom.axis_enu, [0.0, 1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(geom.right_enu, [1.0, 0.0, 0.0], atol=1e-12)
    assert geom.loc_origin_along_m == pytest.approx(3000.0)


@pytest.mark.parametrize("axis", [[0.0, 2.0, 0.0], [0.0, 0.8, 0.6], [0.0, 1.0]])
def test_bad_axis_is_rejected(axis):
    with pytest.raises(ValueError):
        ApproachGeometry(np.zeros(3), np.array(axis), loc_origin_along_m=3000.0)


def test_bad_glide_angle_is_rejected():
    with pytest.raises(ValueError):
        ApproachGeometry(np.zeros(3), np.array([0.0, 1.0, 0.0]), loc_origin_along_m=3000.0, glide_path_deg=0.0)
