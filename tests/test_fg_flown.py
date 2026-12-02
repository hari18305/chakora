"""Flown capture against a stand-in aircraft that flies down the glide path as time passes."""

import dataclasses
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pymap3d
import pytest

from chakora.config import load_camera, load_runway
from chakora.dataset.records import read_records
from chakora.geometry.runway import runway_axis_enu, runway_corners_enu
from chakora.sim.fg_flown import (
    STREAM_PROPS,
    FlownRecorder,
    RunwayFrame,
    StateStream,
    interpolate_state,
    read_stream_row,
    write_stream,
)
from chakora.sim.fg_props import AircraftState

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
RUNWAY = load_runway(CONFIGS / "runway_votv.yaml")
# A quarter-size camera with the same field of view keeps the frames small.
CAM = dataclasses.replace(load_camera(CONFIGS / "camera.yaml"), width_px=480, height_px=270)
AXIS = runway_axis_enu(RUNWAY)
HEADING = math.degrees(math.atan2(AXIS[0], AXIS[1])) % 360.0
THR = (8.4905131, 76.9119324, 12.15)
FRAME = RunwayFrame(runway_corners_enu(RUNWAY), *THR)
SPEED = 36.0  # m/s along the approach


class FlyingFG:
    """Every read advances the sim clock by `step_s`; the aircraft is on the 3 deg path at 3 km at t = 0."""

    def __init__(self, step_s=0.02, heading=HEADING):
        self.t = 0.0
        self.step_s = step_s
        self.heading = heading

    def _state(self) -> AircraftState:
        dist = 3000.0 - SPEED * self.t
        enu = -dist * AXIS + np.array([0.0, 0.0, dist * math.tan(math.radians(3.0))])
        lat, lon, alt = pymap3d.enu2geodetic(*enu, *THR)
        return AircraftState(float(lat), float(lon), float(alt) / 0.3048, 0.0, 0.0, self.heading, self.t)

    def read_state(self) -> AircraftState:
        self.t += self.step_s
        return self._state()

    def get_many(self, paths):
        self.t += self.step_s
        s = self._state()
        known = {"/sim/time/elapsed-sec": s.t_sim, "/position/latitude-deg": s.lat_deg,
                 "/position/longitude-deg": s.lon_deg, "/position/altitude-ft": s.alt_ft,
                 "/orientation/heading-deg": s.heading_deg}
        return [str(known.get(p, 0.0)) for p in paths]


def blank_grab():
    return np.zeros((CAM.height_px, CAM.width_px, 3), dtype=np.uint8)


def make_recorder(tmp_path, fg=None, **kwargs):
    return FlownRecorder(fg or FlyingFG(), blank_grab, FRAME, CAM, tmp_path, sleep=lambda s: None, **kwargs)


def test_interpolation_is_linear_and_wraps_heading():
    a = AircraftState(8.0, 76.0, 1000.0, -2.0, 1.0, 358.0, 10.0)
    b = AircraftState(8.2, 76.4, 900.0, 2.0, 3.0, 4.0, 11.0)
    mid = interpolate_state(a, b, 10.5)
    assert (mid.lat_deg, mid.lon_deg, mid.alt_ft) == pytest.approx((8.1, 76.2, 950.0))
    assert (mid.roll_deg, mid.pitch_deg, mid.t_sim) == pytest.approx((0.0, 2.0, 10.5))
    assert mid.heading_deg == pytest.approx(1.0)  # through north, not the long way round
    assert interpolate_state(a, b, 10.0).heading_deg == pytest.approx(358.0)
    assert interpolate_state(a, a, 10.0) == a


def test_frame_is_stamped_at_the_midpoint_of_the_two_state_reads(tmp_path):
    rec = make_recorder(tmp_path)
    frame = rec.grab_frame("flown-day-0001-00000", "flown-day-0001")
    rec.close()
    # Reads happen at t = 0.02 and t = 0.04.
    assert frame.t_sim == pytest.approx(0.03)
    assert frame.state_image_dt_s == pytest.approx(0.01)
    assert frame.capture_mode == "flown"
    # At t = 0.03 the aircraft has flown 1.08 m from 3 km.
    assert np.hypot(frame.pos_enu[0], frame.pos_enu[1]) == pytest.approx(3000.0 - SPEED * 0.03, abs=0.02)
    # Still on the glide path, so the threshold sits at the image centre.
    np.testing.assert_allclose((frame.corners_px[0] + frame.corners_px[1]) / 2, [240.0, 135.0], atol=0.1)


def test_display_latency_moves_the_stamp_earlier(tmp_path):
    rec = make_recorder(tmp_path, display_latency_s=0.02)
    frame = rec.grab_frame("f-00000", "f")
    rec.close()
    assert frame.t_sim == pytest.approx(0.01)
    assert np.hypot(frame.pos_enu[0], frame.pos_enu[1]) == pytest.approx(3000.0 - SPEED * 0.01, abs=0.02)


def test_record_runs_until_told_to_stop_and_writes_everything(tmp_path):
    rec = make_recorder(tmp_path, condition="dusk", visibility_m=30000.0, sun_elev_deg=-2.0)
    frames = rec.record("flown-dusk-0001", keep_going=lambda last, n: n < 25, fps=10.0)
    rec.close()
    assert len(frames) == 25 and (rec.requested, rec.saved, rec.dropped) == (25, 25, 0)
    assert [f.frame_id for f in frames][:2] == ["flown-dusk-0001-00000", "flown-dusk-0001-00001"]
    times = [f.t_sim for f in frames]
    assert times == sorted(times) and len(set(times)) == 25

    stored = read_records(tmp_path)
    assert len(stored) == 25 and {r.condition for r in stored} == {"dusk"}
    assert all((tmp_path / r.image_path).exists() and (tmp_path / r.mask_path).exists() for r in stored)
    # The aircraft closes on the runway, so the near edge gets wider frame by frame.
    widths = [f.corners_px[1, 0] - f.corners_px[0, 0] for f in frames]
    assert widths == sorted(widths)


def test_frames_without_the_runway_are_dropped_not_saved(tmp_path):
    rec = make_recorder(tmp_path, fg=FlyingFG(heading=(HEADING + 180.0) % 360.0))
    frames = rec.record("flown-day-0002", keep_going=lambda last, n: n < 5)
    rec.close()
    assert frames == [] and (rec.requested, rec.saved, rec.dropped) == (5, 0, 5)
    assert not (tmp_path / "records").exists()


def test_wrong_screen_size_is_an_error(tmp_path):
    rec = FlownRecorder(FlyingFG(), lambda: np.zeros((864, 1536, 3), dtype=np.uint8), FRAME, CAM, tmp_path)
    with pytest.raises(RuntimeError, match="1536x864"):
        rec.grab_frame("f-0", "f")
    rec.close()


def test_runway_frame_from_json():
    data = {"threshold": {"lat_deg": 8.49, "lon_deg": 76.91, "elev_m": 12.0},
            "corners_enu": np.arange(12.0).reshape(4, 3).tolist()}
    frame = RunwayFrame.from_json(data)
    assert frame.corners_enu.shape == (4, 3) and (frame.thr_lat, frame.thr_lon, frame.thr_elev_m) == (8.49, 76.91, 12.0)


def test_stream_row_has_every_column():
    row = read_stream_row(FlyingFG())
    assert set(row) == set(STREAM_PROPS)
    assert row["t_sim"] == pytest.approx(0.02) and row["heading_deg"] == pytest.approx(HEADING)


def test_state_stream_collects_rows_in_time_order_and_saves_them(tmp_path):
    stream = StateStream(FlyingFG(), min_period_s=0.001).start()
    while len(stream.rows) < 30:
        pass
    rows = stream.stop()
    times = [r["t_sim"] for r in rows]
    assert len(rows) >= 30 and times == sorted(times) and len(set(times)) == len(times)

    path = tmp_path / "flown" / "states.parquet"
    write_stream(rows, path)
    table = pq.read_table(path)
    assert table.num_rows == len(rows) and set(table.column_names) == set(STREAM_PROPS)


def test_state_stream_reports_a_failed_connection():
    class Broken:
        def get_many(self, paths):
            raise OSError("socket closed")

    stream = StateStream(Broken()).start()
    with pytest.raises(RuntimeError, match="state stream failed"):
        stream.stop()
