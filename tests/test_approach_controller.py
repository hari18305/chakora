"""Sign and limit checks for the approach controller, on a runway pointing north."""

import numpy as np
import pytest

from chakora.control.approach import ApproachController, ApproachGains, wrap_deg
from chakora.pose.guidance import ApproachGeometry

GEOM = ApproachGeometry(np.zeros(3), np.array([0.0, 1.0, 0.0]), loc_origin_along_m=3000.0)
TAN3 = np.tan(np.radians(3.0))


def on_path(dist=3000.0, right=0.0, above=0.0):
    return np.array([right, -dist, dist * TAN3 + above])


def step(pos, roll=0.0, pitch=None, heading=0.0, speed=70.0, **kwargs):
    ctrl = ApproachController(GEOM)
    if pitch is None:
        pitch = -3.0 + ctrl.gains.pitch_trim_deg  # the attitude that holds the glide path
    return ctrl.update(pos, roll, pitch, heading, speed, **kwargs)


def test_wrap_deg():
    assert wrap_deg(190.0) == pytest.approx(-170.0)
    assert wrap_deg(-190.0) == pytest.approx(170.0)
    assert wrap_deg(359.0 - 1.0) == pytest.approx(-2.0)


def test_on_path_on_speed_is_trimmed():
    c = step(on_path())
    g = ApproachGains()
    assert c.aileron == pytest.approx(0.0, abs=1e-9)
    assert c.elevator == pytest.approx(g.elevator_trim, abs=1e-9)
    assert c.throttle == pytest.approx(g.throttle_trim, abs=1e-9)
    assert c.rudder == 0.0


def test_right_of_centreline_rolls_left_and_left_rolls_right():
    assert step(on_path(right=60.0)).aileron < -0.05
    assert step(on_path(right=-60.0)).aileron > 0.05


def test_heading_error_alone_is_corrected():
    assert step(on_path(), heading=8.0).aileron < 0.0  # pointing right of the runway: roll left
    assert step(on_path(), heading=352.0).aileron > 0.0  # wraps through north


def test_bank_is_levelled_and_roll_rate_is_damped():
    assert step(on_path(), roll=10.0).aileron < 0.0
    assert step(on_path(), roll_rate_degps=10.0).aileron < 0.0


def test_intercept_angle_and_bank_are_limited():
    far_right = step(on_path(right=5000.0))
    g = ApproachGains()
    assert far_right.aileron == pytest.approx(-g.aileron_per_bank_deg * g.bank_max_deg)
    # Once established on the 30 deg intercept with the bank held, nothing more is asked for.
    intercepting = step(on_path(right=5000.0), heading=360.0 - g.intercept_max_deg)
    assert intercepting.aileron == pytest.approx(0.0, abs=1e-9)


def test_above_path_pushes_down_and_below_pulls_up():
    assert step(on_path(above=30.0)).elevator > 0.02  # positive elevator is nose down
    assert step(on_path(above=-30.0)).elevator < -0.02


def test_pitch_attitude_and_rate_feed_back():
    assert step(on_path(), pitch=5.0).elevator > 0.0  # nose too high: push
    assert step(on_path(), pitch_rate_degps=5.0).elevator > 0.0  # pitching up: push


def test_slow_adds_power_and_fast_removes_it():
    trim = ApproachGains().throttle_trim
    assert step(on_path(), speed=60.0).throttle > trim + 0.2
    assert step(on_path(), speed=80.0).throttle < trim - 0.2


def test_outputs_are_clamped():
    c = step(on_path(right=-9000.0, above=-500.0), roll=-60.0, pitch=-40.0, speed=20.0)
    assert (c.aileron, c.elevator, c.throttle) == (1.0, -1.0, 1.0)
    c = step(on_path(above=500.0), pitch=40.0, speed=200.0)
    assert c.elevator == 1.0 and c.throttle == 0.0


def test_integrators_build_up_against_a_steady_error_and_are_limited():
    ctrl = ApproachController(GEOM)
    pitch = -3.0 + ctrl.gains.pitch_trim_deg
    first = ctrl.update(on_path(above=-10.0), 0.0, pitch, 0.0, 65.0, dt=0.05)
    for _ in range(400):  # 20 s low and slow
        later = ctrl.update(on_path(above=-10.0), 0.0, pitch, 0.0, 65.0, dt=0.05)
    assert later.elevator < first.elevator  # pulling harder
    assert later.throttle > first.throttle
    for _ in range(40000):
        last = ctrl.update(on_path(above=-10.0), 0.0, pitch, 0.0, 65.0, dt=0.05)
    g = ctrl.gains
    assert ctrl._pitch_integral_deg == pytest.approx(g.pitch_integral_max_deg)
    assert ctrl._throttle_integral == pytest.approx(g.throttle_integral_max)
    assert -1.0 <= last.elevator <= 1.0


def test_runway_heading_comes_from_the_geometry():
    h = np.radians(135.85)
    geom = ApproachGeometry(np.zeros(3), np.array([np.sin(h), np.cos(h), 0.0]), loc_origin_along_m=3000.0)
    ctrl = ApproachController(geom)
    assert ctrl.runway_heading_deg == pytest.approx(135.85)
    pos = -3000.0 * geom.axis_enu + np.array([0.0, 0.0, 3000.0 * TAN3])
    c = ctrl.update(pos, 0.0, -3.0 + ctrl.gains.pitch_trim_deg, 135.85, 70.0)
    assert c.aileron == pytest.approx(0.0, abs=1e-9)
