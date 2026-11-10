"""Runway corner specs. Skipped until geometry/runway.py is implemented by hand.

These only pin down what the docstring fixes. Where the far edge sits (far
pavement end or far threshold) is a decision recorded in docs/geometry.md, so
the length check accepts either.
"""

from pathlib import Path

import numpy as np
import pytest

from chakora.config import load_runway
from chakora.geometry import runway as runway_mod

RUNWAY = load_runway(Path(__file__).resolve().parents[1] / "configs" / "runway_votv.yaml")

try:
    runway_mod.runway_corners_enu(RUNWAY)
    IMPLEMENTED = True
except NotImplementedError:
    IMPLEMENTED = False

pytestmark = pytest.mark.skipif(not IMPLEMENTED, reason="runway.py not implemented yet")


def bearing_deg(vec_enu):
    """True bearing of a horizontal ENU vector, clockwise from north."""
    return np.degrees(np.arctan2(vec_enu[0], vec_enu[1])) % 360.0


@pytest.fixture
def corners():
    return runway_mod.runway_corners_enu(RUNWAY)


def test_shape(corners):
    assert corners.shape == (4, 3)


def test_origin_is_the_middle_of_the_near_edge(corners):
    near_left, near_right = corners[0], corners[1]
    np.testing.assert_allclose((near_left + near_right) / 2, np.zeros(3), atol=1e-6)


def test_width(corners):
    near_left, near_right, far_right, far_left = corners
    assert np.linalg.norm(near_left - near_right) == pytest.approx(RUNWAY.label_width_m, abs=0.01)
    assert np.linalg.norm(far_left - far_right) == pytest.approx(RUNWAY.label_width_m, abs=0.01)
    assert RUNWAY.label_width_m == pytest.approx(RUNWAY.width_m + 2 * RUNWAY.asphalt_margin_m)


def test_runway_points_along_the_landing_heading(corners):
    near_mid = (corners[0] + corners[1]) / 2
    far_mid = (corners[2] + corners[3]) / 2
    assert bearing_deg(far_mid - near_mid) == pytest.approx(RUNWAY.landing_end.heading_deg_true, abs=1.0)


def test_left_and_right_are_as_seen_on_final(corners):
    # Landing on heading 136 (south-east), the pilot's left is toward 046 (north-east).
    near_left, near_right, far_right, far_left = corners
    left_bearing = (RUNWAY.landing_end.heading_deg_true - 90.0) % 360.0
    assert bearing_deg(near_left - near_right) == pytest.approx(left_bearing, abs=1.0)
    assert bearing_deg(far_left - far_right) == pytest.approx(left_bearing, abs=1.0)


def test_is_a_rectangle(corners):
    near_left, near_right, far_right, far_left = corners
    np.testing.assert_allclose(far_left - near_left, far_right - near_right, atol=0.01)
    assert np.linalg.norm(far_right - near_left) == pytest.approx(np.linalg.norm(far_left - near_right), abs=0.01)


def test_length_is_between_far_threshold_and_far_pavement_end(corners):
    length = np.linalg.norm((corners[2] + corners[3]) / 2)
    to_far_end = RUNWAY.length_m - RUNWAY.landing_end.displaced_threshold_m
    to_far_threshold = to_far_end - RUNWAY.far_end.displaced_threshold_m
    assert to_far_threshold - 5.0 <= length <= to_far_end + 5.0


def test_runway_is_flat_to_within_a_metre(corners):
    assert np.abs(corners[:, 2]).max() < 1.0


def test_pavement_end_option_lengthens_the_runway(corners):
    full = runway_mod.runway_corners_enu(RUNWAY, use_displaced_threshold=False)
    assert full.shape == (4, 3)
    extra = np.linalg.norm(full[3] - full[0]) - np.linalg.norm(corners[3] - corners[0])
    assert extra == pytest.approx(RUNWAY.landing_end.displaced_threshold_m, abs=5.0)
