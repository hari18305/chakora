import numpy as np
import pytest

from chakora.dataset.labels import label_frame, render_mask

W, H = 640, 360
FX = (W / 2) / np.tan(np.radians(25.0))
K = np.array([[FX, 0.0, W / 2], [0.0, FX, H / 2], [0.0, 0.0, 1.0]])
CORNERS = np.array([[-22.5, 0.0, 0.0], [22.5, 0.0, 0.0], [22.5, 3000.0, 0.0], [-22.5, 3000.0, 0.0]])
R_ENU_BODY_NORTH = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])  # level, heading north
C3, S3 = np.cos(np.radians(3.0)), np.sin(np.radians(3.0))
R_BODY_CAM = np.array([[0.0, -S3, C3], [1.0, 0.0, 0.0], [0.0, C3, S3]])  # tilted 3 deg down


def label(pos, R_enu_body=R_ENU_BODY_NORTH):
    return label_frame(np.asarray(pos, dtype=float), R_enu_body, CORNERS, K, R_BODY_CAM, None, W, H)


def on_path(dist, lateral=0.0):
    return [lateral, -dist, dist * np.tan(np.radians(3.0))]


def test_runway_ahead_is_fully_visible():
    lab = label(on_path(2000.0))
    assert lab.usable
    assert lab.corners_visible.all()
    np.testing.assert_allclose((lab.corners_px[0] + lab.corners_px[1]) / 2, [W / 2, H / 2], atol=1e-6)
    assert len(lab.polygon_px) == 4


def test_mask_matches_the_polygon_area():
    lab = label(on_path(1000.0))
    px = lab.corners_px
    # Shoelace area of the quad, in pixels.
    x, y = px[:, 0], px[:, 1]
    shoelace = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    assert lab.mask_area_px == pytest.approx(shoelace, rel=0.05)


def test_mask_is_binary_and_sits_on_the_runway():
    lab = label(on_path(1000.0))
    mask = render_mask(lab.polygon_px, W, H)
    assert mask.shape == (H, W) and mask.dtype == np.uint8
    assert set(np.unique(mask)) == {0, 255}
    centre = lab.corners_px.mean(axis=0)
    assert mask[int(centre[1]), int(centre[0])] == 255
    assert mask[5, 5] == 0 and mask[H - 5, 5] == 0


def test_mask_boundary_follows_the_half_pixel_convention():
    # A square covering continuous [10, 20) x [10, 20) fills exactly pixel indices 10..19.
    square = np.array([[10.0, 10.0], [20.0, 10.0], [20.0, 20.0], [10.0, 20.0]])
    mask = render_mask(square, 64, 64)
    assert mask[10:20, 10:20].all()
    assert np.count_nonzero(mask) == 100
    # A pixel is kept when at least half of it is covered: 10.3..19.7 still fills 10..19.
    assert np.count_nonzero(render_mask(square + [[0.3, 0.3], [-0.3, 0.3], [-0.3, -0.3], [0.3, -0.3]], 64, 64)) == 100
    # Entirely off-image polygons give an empty mask.
    assert not render_mask(square + 500.0, 64, 64).any()


def test_looking_away_is_not_usable():
    away = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])  # level, heading south
    lab = label(on_path(2000.0), away)
    assert not lab.usable
    assert not lab.corners_visible.any()
    assert np.isnan(lab.corners_px).all()
    assert lab.mask_area_px == 0


def test_runway_off_to_the_side_is_not_usable():
    yaw_40_right = np.array([[np.sin(np.radians(40)), np.cos(np.radians(40)), 0.0],
                             [np.cos(np.radians(40)), -np.sin(np.radians(40)), 0.0],
                             [0.0, 0.0, -1.0]])
    lab = label(on_path(2000.0), yaw_40_right)
    assert not lab.usable


def test_partly_visible_runway_is_usable_with_flags():
    # Close in and well left: the near-right corner leaves the image, the far end stays.
    lab = label([0.0, -150.0, 60.0])
    assert lab.usable
    assert not lab.corners_visible[:2].all()
    assert lab.corners_visible[2:].all()
    assert lab.mask_area_px > 0


def test_over_the_runway_the_polygon_is_clipped_at_the_camera_plane():
    # Past the threshold: the near corners are behind the camera, the far end ahead.
    lab = label([0.0, 500.0, 40.0])
    assert np.isnan(lab.corners_px[:2]).all() and not lab.corners_visible[:2].any()
    assert lab.corners_visible[2:].all()
    assert len(lab.polygon_px) == 4  # two far corners plus two clip points
    assert np.isfinite(lab.polygon_px).all()
    assert lab.usable


def test_tiny_runway_below_the_area_floor_is_not_usable():
    lab = label_frame(np.array(on_path(2000.0)), R_ENU_BODY_NORTH, CORNERS, K, R_BODY_CAM, None, W, H,
                      min_area_px=1e6)
    assert not lab.usable
