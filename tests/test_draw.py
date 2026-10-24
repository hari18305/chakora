import numpy as np
import pytest

from chakora.viz.draw import blank_image, draw_quad


def test_draw_quad_marks_pixels():
    img = blank_image(200, 100)
    before = img.copy()
    draw_quad(img, np.array([[20, 20], [180, 20], [180, 80], [20, 80]]), label_corners=False)
    assert (img != before).any()
    assert (img[50, 100] == before[50, 100]).all()  # interior left untouched


def test_draw_quad_rejects_wrong_shape():
    with pytest.raises(ValueError):
        draw_quad(blank_image(10, 10), np.zeros((3, 2)))
