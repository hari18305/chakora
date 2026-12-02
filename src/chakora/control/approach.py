"""A simple approach controller: fly down the glide path on the runway centreline.

Used in Phase 1 to fly scripted approaches for flown capture, steering from the TRUE state.
Phase 7 reuses the same laws with the estimated state instead.

Outputs follow FlightGear's /controls/flight conventions, checked against the c172p:
  aileron  +1 rolls right
  elevator +1 pushes the nose down
  rudder   +1 yaws right
  throttle 0..1

The laws are cascaded proportional loops with rate damping and two slow integrators:
  lateral offset -> heading offset to steer back -> bank angle -> aileron
  height error   -> flight path angle -> pitch attitude -> elevator
  airspeed error -> throttle
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chakora.pose.guidance import ApproachGeometry, compute_guidance


@dataclass(frozen=True)
class ApproachGains:
    # Lateral
    intercept_deg_per_m: float = 0.12  # heading offset commanded per metre off the centreline
    intercept_max_deg: float = 30.0
    bank_per_heading_deg: float = 1.2  # bank commanded per degree of heading error
    bank_max_deg: float = 20.0
    aileron_per_bank_deg: float = 0.035
    aileron_per_roll_rate: float = 0.008  # per deg/s
    # Vertical
    path_deg_per_m: float = 0.06  # flight path correction per metre off the glide path
    path_corr_max_deg: float = 3.0
    pitch_trim_deg: float = 1.5  # angle of attack on approach: pitch = flight path + this
    pitch_integral_per_m_s: float = 0.01  # deg of pitch per metre-second of height error
    pitch_integral_max_deg: float = 4.0
    elevator_per_pitch_deg: float = 0.05
    elevator_per_pitch_rate: float = 0.012  # per deg/s
    elevator_trim: float = 0.0
    # Speed
    throttle_trim: float = 0.45
    throttle_per_kt: float = 0.04
    throttle_integral_per_kt_s: float = 0.004
    throttle_integral_max: float = 0.3


@dataclass(frozen=True)
class Controls:
    aileron: float
    elevator: float
    rudder: float
    throttle: float


def wrap_deg(angle: float) -> float:
    """Wrap an angle into (-180, 180]."""
    return (angle + 180.0) % 360.0 - 180.0


class ApproachController:
    """Steers toward the centreline and the glide path defined by an ApproachGeometry."""

    def __init__(self, geom: ApproachGeometry, target_speed_kt: float = 70.0, gains: ApproachGains | None = None):
        self.geom = geom
        self.target_speed_kt = target_speed_kt
        self.gains = gains or ApproachGains()
        self.runway_heading_deg = float(np.degrees(np.arctan2(geom.axis_enu[0], geom.axis_enu[1])) % 360.0)
        self._pitch_integral_deg = 0.0
        self._throttle_integral = 0.0

    def update(
        self,
        pos_enu: np.ndarray,
        roll_deg: float,
        pitch_deg: float,
        heading_deg: float,
        airspeed_kt: float,
        roll_rate_degps: float = 0.0,
        pitch_rate_degps: float = 0.0,
        dt: float = 0.05,
    ) -> Controls:
        g = self.gains
        guidance = compute_guidance(pos_enu, self.geom)

        # Lateral: right of the centreline -> steer left of the runway heading.
        heading_cmd = float(np.clip(-g.intercept_deg_per_m * guidance.lateral_m,
                                    -g.intercept_max_deg, g.intercept_max_deg))
        heading_err = heading_cmd - wrap_deg(heading_deg - self.runway_heading_deg)
        bank_cmd = float(np.clip(g.bank_per_heading_deg * heading_err, -g.bank_max_deg, g.bank_max_deg))
        aileron = g.aileron_per_bank_deg * (bank_cmd - roll_deg) - g.aileron_per_roll_rate * roll_rate_degps

        # Vertical: above the path -> descend more steeply.
        path_corr = float(np.clip(g.path_deg_per_m * guidance.vertical_m, -g.path_corr_max_deg, g.path_corr_max_deg))
        self._pitch_integral_deg = float(np.clip(
            self._pitch_integral_deg - g.pitch_integral_per_m_s * guidance.vertical_m * dt,
            -g.pitch_integral_max_deg, g.pitch_integral_max_deg))
        pitch_cmd = -self.geom.glide_path_deg - path_corr + g.pitch_trim_deg + self._pitch_integral_deg
        # Elevator is positive nose-down, so a nose-up demand is negative.
        elevator = (g.elevator_trim - g.elevator_per_pitch_deg * (pitch_cmd - pitch_deg)
                    + g.elevator_per_pitch_rate * pitch_rate_degps)

        # Speed on throttle.
        speed_err = self.target_speed_kt - airspeed_kt
        self._throttle_integral = float(np.clip(
            self._throttle_integral + g.throttle_integral_per_kt_s * speed_err * dt,
            -g.throttle_integral_max, g.throttle_integral_max))
        throttle = g.throttle_trim + g.throttle_per_kt * speed_err + self._throttle_integral

        return Controls(
            aileron=float(np.clip(aileron, -1.0, 1.0)),
            elevator=float(np.clip(elevator, -1.0, 1.0)),
            rudder=0.0,
            throttle=float(np.clip(throttle, 0.0, 1.0)),
        )
