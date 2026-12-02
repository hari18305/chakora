import numpy as np
import pytest

from chakora.detection.export import downscale_frame, padded_size


def test_padded_size_rounds_up_to_32():
    assert padded_size(960, 540) == (960, 544)
    assert padded_size(64, 64) == (64, 64)
    assert padded_size(33, 1) == (64, 32)


def test_downscale_keeps_a_feature_at_the_scaled_corner():
    img = np.zeros((36, 64, 3), dtype=np.uint8)
    img[6:8, 10:12] = 255  # a 2x2 block whose centre is at continuous (11, 7)
    out, corners = downscale_frame(img, np.array([[11.0, 7.0]] * 4), 0.5)

    assert out.shape == (32, 32, 3)  # 32x18 padded to 32x32
    grey = out[..., 0].astype(np.float64)
    ys, xs = np.mgrid[0:grey.shape[0], 0:grey.shape[1]]
    centroid = np.array([(grey * (xs + 0.5)).sum(), (grey * (ys + 0.5)).sum()]) / grey.sum()
    np.testing.assert_allclose(centroid, [5.5, 3.5], atol=1e-9)
    np.testing.assert_allclose(corners[0], centroid)


def test_padding_is_black_and_does_not_shift_the_image():
    img = np.full((36, 64, 3), 100, dtype=np.uint8)
    out, _ = downscale_frame(img, np.zeros((4, 2)), 0.5)
    assert (out[:18] == 100).all()
    assert (out[18:] == 0).all()


def test_uneven_scale_is_rejected():
    with pytest.raises(ValueError):
        downscale_frame(np.zeros((35, 64, 3), dtype=np.uint8), np.zeros((4, 2)), 0.5)
    with pytest.raises(ValueError):
        downscale_frame(np.zeros((36, 64, 3), dtype=np.uint8), np.zeros((4, 2)), 1.5)


def test_runway_visible_against_the_visibility():
    from chakora.detection.export import runway_visible

    assert runway_visible(3000.0, 4000.0)
    assert not runway_visible(5000.0, 4000.0)
    assert runway_visible(5000.0, None)  # unknown visibility: assume clear
    assert runway_visible(5000.0, float("nan"))
    assert runway_visible(5000.0, 4000.0, max_ratio=1.5)
