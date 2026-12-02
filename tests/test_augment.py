import numpy as np
import pytest

from chakora.detection.augment import (
    AugmentConfig,
    affine_matrix,
    apply_affine,
    augment,
    continuous_to_index_affine,
    photometric,
    random_affine,
    warp,
)

W, H = 200, 120


def blob_image(center, sigma=2.0):
    """A smooth Gaussian spot centred at a continuous coordinate, so interpolation is accurate."""
    ys, xs = np.mgrid[0:H, 0:W]
    d2 = (xs + 0.5 - center[0]) ** 2 + (ys + 0.5 - center[1]) ** 2
    spot = 255.0 * np.exp(-d2 / (2 * sigma**2))
    return np.repeat(spot[..., None], 3, axis=2).astype(np.float32)


def centroid(img):
    grey = img[..., 0].astype(np.float64)
    ys, xs = np.mgrid[0:grey.shape[0], 0:grey.shape[1]]
    return np.array([(grey * (xs + 0.5)).sum(), (grey * (ys + 0.5)).sum()]) / grey.sum()


def test_identity_affine_is_identity_in_index_coordinates():
    M = affine_matrix((W / 2, H / 2), 0.0, 1.0, (0.0, 0.0))
    np.testing.assert_allclose(continuous_to_index_affine(M), [[1, 0, 0], [0, 1, 0]], atol=1e-12)


@pytest.mark.parametrize("rotation, scale, shift", [(4.0, 1.05, (3.2, -2.7)), (-5.0, 0.9, (-6.0, 4.5)),
                                                    (0.0, 1.0, (0.25, 0.75))])
def test_warped_corner_lands_on_the_warped_image_feature(rotation, scale, shift):
    corner = np.array([[71.3, 48.6]])
    M = affine_matrix((W / 2, H / 2), rotation, scale, shift)
    out, moved = warp(blob_image(corner[0]), corner, M)
    np.testing.assert_allclose(centroid(out), moved[0], atol=0.02)


def test_random_affine_keeps_every_corner_in_view():
    corners = np.array([[3.0, 117.0], [197.0, 117.0], [150.0, 3.0], [50.0, 3.0]])  # near the edges
    cfg = AugmentConfig(max_rotation_deg=10.0, max_shift_frac=0.2, margin_px=2.0)
    img = np.zeros((H, W, 3), dtype=np.uint8)
    for seed in range(200):
        _, moved = random_affine(img, corners, cfg, np.random.default_rng(seed))
        assert (moved[:, 0] >= 2.0).all() and (moved[:, 0] <= W - 2.0).all()
        assert (moved[:, 1] >= 2.0).all() and (moved[:, 1] <= H - 2.0).all()


def test_corner_order_is_never_swapped():
    # No flip: near-left stays left of near-right, far-left left of far-right.
    corners = np.array([[60.0, 100.0], [140.0, 100.0], [104.0, 40.0], [96.0, 40.0]])
    img = np.zeros((H, W, 3), dtype=np.uint8)
    cfg = AugmentConfig(p_affine=1.0)
    for seed in range(100):
        _, moved = augment(img, corners, cfg, np.random.default_rng(seed))
        assert moved[0, 0] < moved[1, 0] and moved[3, 0] < moved[2, 0]


def test_photometric_keeps_shape_and_type_and_leaves_corners_alone():
    img = np.random.default_rng(0).integers(0, 256, (H, W, 3), dtype=np.uint8)
    cfg = AugmentConfig(p_affine=0.0, p_color=1.0, p_haze=1.0, p_blur=1.0, p_noise=1.0, p_jpeg=1.0)
    out = photometric(img, cfg, np.random.default_rng(1))
    assert out.shape == img.shape and out.dtype == np.uint8
    corners = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    _, same = augment(img, corners, cfg, np.random.default_rng(2))
    np.testing.assert_array_equal(same, corners)


def test_augmentation_is_repeatable_for_a_seed():
    img = np.random.default_rng(0).integers(0, 256, (H, W, 3), dtype=np.uint8)
    corners = np.array([[60.0, 100.0], [140.0, 100.0], [104.0, 40.0], [96.0, 40.0]])
    a = augment(img, corners, AugmentConfig(), np.random.default_rng(7))
    b = augment(img, corners, AugmentConfig(), np.random.default_rng(7))
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


def test_apply_affine_matches_matrix_product():
    M = affine_matrix((10.0, 20.0), 30.0, 2.0, (1.0, -1.0))
    p = np.array([[3.0, 4.0]])
    np.testing.assert_allclose(apply_affine(p, M)[0], M @ np.array([3.0, 4.0, 1.0]))
