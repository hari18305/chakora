"""Edge QA on synthetic images: a grey runway on green grass at a known offset from the label."""

import numpy as np
import pytest

from chakora.eval.edge_qa import boundary_offset, greenness, measure_edges, side_offsets

W, H = 640, 480
GRASS, ASPHALT = (40, 140, 60), (70, 70, 70)  # BGR


def render(corners_px):
    """Antialiased grey convex quad on grass: exact inside test at 4x4 points per pixel, averaged down."""
    s = 4
    centres_x = (np.arange(W * s) + 0.5) / s
    centres_y = (np.arange(H * s) + 0.5) / s
    x, y = np.meshgrid(centres_x, centres_y)
    corners = np.asarray(corners_px, dtype=np.float64)
    sides = []
    for a, b in zip(corners, np.roll(corners, -1, axis=0), strict=True):
        sides.append((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]))
    inside = np.all(np.array(sides) >= 0, axis=0) | np.all(np.array(sides) <= 0, axis=0)
    coverage = inside.reshape(H, s, W, s).mean(axis=(1, 3))[..., None]
    img = coverage * np.array(ASPHALT) + (1.0 - coverage) * np.array(GRASS)
    return img.astype(np.uint8)


# near-left, near-right, far-right, far-left
LABEL = np.array([[220.0, 400.0], [420.0, 400.0], [345.0, 120.0], [295.0, 120.0]])


def test_greenness_separates_grass_from_asphalt():
    img = render(LABEL)
    g = greenness(img)
    assert g[10, 10] > 50 and abs(g[300, 320]) < 5


def test_exact_label_measures_near_zero():
    res = measure_edges(render(LABEL), LABEL)
    assert np.abs(side_offsets(res)).max() < 0.15
    assert abs(res["far_end_px"]) < 0.15


@pytest.mark.parametrize("grow", [2.0, -1.5])
def test_wider_or_narrower_runway_is_measured_with_the_right_sign(grow):
    # Move the drawn side edges outward by `grow` pixels (measured horizontally).
    drawn = LABEL + np.array([[-grow, 0.0], [grow, 0.0], [grow, 0.0], [-grow, 0.0]])
    res = measure_edges(render(drawn), LABEL)
    # The edges lean, so the perpendicular offset is a little less than the horizontal shift.
    lean = np.cos(np.arctan2(75.0, 280.0))
    for value in side_offsets(res):
        assert value == pytest.approx(grow * lean, abs=0.2)


def test_sideways_shift_gives_opposite_signs_on_the_two_sides():
    res = measure_edges(render(LABEL + [1.5, 0.0]), LABEL)
    assert res["left"]["near_px"] < -1.0 and res["right"]["near_px"] > 1.0


def test_longer_runway_is_seen_at_the_far_end():
    drawn = LABEL.copy()
    drawn[2:, 1] -= 3.0  # far edge 3 px further up the image
    res = measure_edges(render(drawn), LABEL)
    assert res["far_end_px"] == pytest.approx(3.0, abs=0.3)


def test_no_edge_gives_none():
    all_grass = np.full((H, W, 3), GRASS, dtype=np.uint8)
    res = measure_edges(all_grass, LABEL)
    assert res == {"left": None, "right": None, "far_end_px": None}
    assert side_offsets(res) == []


def test_profile_leaving_the_image_is_skipped():
    field = greenness(render(LABEL))
    assert boundary_offset(field, np.array([2.0, 200.0]), np.array([-1.0, 0.0]), 8.0, 8.0) is None
