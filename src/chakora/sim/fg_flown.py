"""Flown capture: frames and state from a real approach, in real time (BUILD_PLAN Phase 1).

Placed capture freezes the world for every frame. Flown capture lets FlightGear's flight model
fly and records two things against the simulator's own clock (/sim/time/elapsed-sec):

  - frames, grabbed from the screen at about 10 Hz (FlightGear's own screenshot command takes
    about 2 s, far too slow), and
  - a state stream, read as fast as the property server allows on a second connection.

A frame cannot be paired with its state exactly. The state is read just before and just after
each grab; the frame is stamped at the midpoint and its state interpolated there. Half the gap
between the two reads is stored as state_image_dt_s, the bound on the pairing error.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from chakora.config import CameraConfig
from chakora.dataset.labels import label_frame, render_mask
from chakora.dataset.records import write_record
from chakora.geometry.camera import intrinsics_from_fov
from chakora.geometry.frames import geodetic_to_enu, rotation_body_to_enu, rotation_camera_to_body
from chakora.sim.fg_capture import WriteQueue
from chakora.sim.fg_props import AircraftState
from chakora.types import FrameRecord

FT = 0.3048

# Extra properties logged in the state stream, for the inertial simulation in Phase 5.
STREAM_PROPS = {
    "t_sim": "/sim/time/elapsed-sec",
    "lat_deg": "/position/latitude-deg",
    "lon_deg": "/position/longitude-deg",
    "alt_ft": "/position/altitude-ft",
    "roll_deg": "/orientation/roll-deg",
    "pitch_deg": "/orientation/pitch-deg",
    "heading_deg": "/orientation/heading-deg",
    "v_north_fps": "/velocities/speed-north-fps",
    "v_east_fps": "/velocities/speed-east-fps",
    "v_down_fps": "/velocities/speed-down-fps",
    "roll_rate_degps": "/orientation/roll-rate-degps",
    "pitch_rate_degps": "/orientation/pitch-rate-degps",
    "yaw_rate_degps": "/orientation/yaw-rate-degps",
    "accel_x_fps2": "/accelerations/pilot/x-accel-fps_sec",
    "accel_y_fps2": "/accelerations/pilot/y-accel-fps_sec",
    "accel_z_fps2": "/accelerations/pilot/z-accel-fps_sec",
    "airspeed_kt": "/velocities/airspeed-kt",
    "agl_ft": "/position/altitude-agl-ft",
}


def read_stream_row(fg) -> dict[str, float]:
    """One state sample, all properties from the same simulator frame."""
    values = fg.get_many(list(STREAM_PROPS.values()))
    return {name: float(text) if text else float("nan") for name, text in zip(STREAM_PROPS, values, strict=True)}


class StateStream:
    """Reads the state continuously on its own connection, in a background thread."""

    def __init__(self, fg, min_period_s: float = 0.0, on_row: Callable[[dict[str, float]], None] | None = None):
        """on_row, if given, is called with every new sample on the stream's thread: the place
        to run a controller that must see each state exactly once."""
        self._fg = fg
        self._min_period_s = min_period_s
        self._on_row = on_row
        self.rows: list[dict[str, float]] = []
        self._stop = threading.Event()
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> StateStream:
        self._thread.start()
        return self

    def _run(self) -> None:
        last_t = None
        try:
            while not self._stop.is_set():
                row = read_stream_row(self._fg)
                if row["t_sim"] != last_t:  # the sim clock stands still while paused
                    self.rows.append(row)
                    last_t = row["t_sim"]
                    if self._on_row is not None:
                        self._on_row(row)
                if self._min_period_s:
                    time.sleep(self._min_period_s)
        except BaseException as e:  # noqa: BLE001 - reported from stop()
            self._error = e

    def stop(self) -> list[dict[str, float]]:
        self._stop.set()
        self._thread.join(timeout=10.0)
        if self._error is not None:
            raise RuntimeError(f"state stream failed: {self._error!r}") from self._error
        return self.rows


def write_stream(rows: list[dict[str, float]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def _lerp_angle_deg(a: float, b: float, w: float) -> float:
    """Interpolate between two angles the short way round."""
    return (a + w * ((b - a + 180.0) % 360.0 - 180.0)) % 360.0


def interpolate_state(s0: AircraftState, s1: AircraftState, t: float) -> AircraftState:
    """State at sim time t, between (or at) two samples."""
    if s1.t_sim == s0.t_sim:
        return s0
    w = (t - s0.t_sim) / (s1.t_sim - s0.t_sim)

    def lerp(a: float, b: float) -> float:
        return a + w * (b - a)

    roll = _lerp_angle_deg(s0.roll_deg, s1.roll_deg, w)
    return AircraftState(
        lat_deg=lerp(s0.lat_deg, s1.lat_deg),
        lon_deg=lerp(s0.lon_deg, s1.lon_deg),
        alt_ft=lerp(s0.alt_ft, s1.alt_ft),
        roll_deg=roll - 360.0 if roll > 180.0 else roll,
        pitch_deg=lerp(s0.pitch_deg, s1.pitch_deg),
        heading_deg=_lerp_angle_deg(s0.heading_deg, s1.heading_deg, w),
        t_sim=t,
    )


@dataclass(frozen=True)
class RunwayFrame:
    """The 3D runway the labels are made from: what placed capture wrote to runway.json."""

    corners_enu: np.ndarray
    thr_lat: float
    thr_lon: float
    thr_elev_m: float

    @classmethod
    def from_json(cls, data: dict) -> RunwayFrame:
        thr = data["threshold"]
        return cls(np.array(data["corners_enu"], dtype=np.float64), thr["lat_deg"], thr["lon_deg"], thr["elev_m"])


class FlownRecorder:
    """Grabs frames during a flown approach and writes labelled records."""

    def __init__(
        self,
        fg,
        grab: Callable[[], np.ndarray],
        runway: RunwayFrame,
        cam: CameraConfig,
        dataset_dir: Path,
        condition: str = "day",
        visibility_m: float = float("nan"),
        sun_elev_deg: float = float("nan"),
        display_latency_s: float = 0.0,
        clock: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.fg = fg
        self._grab = grab
        self.runway = runway
        self.cam = cam
        self.dataset_dir = Path(dataset_dir)
        self.condition = condition
        self.visibility_m = visibility_m
        self.sun_elev_deg = sun_elev_deg
        self.display_latency_s = display_latency_s
        self._clock = clock
        self._sleep = sleep
        self.K = intrinsics_from_fov(cam.width_px, cam.height_px, cam.hfov_deg)
        self.R_body_cam = rotation_camera_to_body(cam.mount_pitch_deg, cam.mount_yaw_deg)
        # Encoding a frame takes longer than grabbing one; a few workers keep up at 10 Hz, and the
        # bound makes the grab wait, instead of memory growing, if they ever do not.
        self._writes = WriteQueue(maxsize=12, workers=3)
        self.requested = 0
        self.saved = 0
        self.dropped = 0  # runway not in view

    def grab_frame(self, frame_id: str, approach_id: str) -> FrameRecord | None:
        """One frame: state, screen, state; label at the midpoint."""
        self.requested += 1
        s0 = self.fg.read_state()
        img = self._grab()
        s1 = self.fg.read_state()
        cam = self.cam
        if img.shape[:2] != (cam.height_px, cam.width_px):
            raise RuntimeError(
                f"frame is {img.shape[1]}x{img.shape[0]}, camera config is {cam.width_px}x{cam.height_px}"
            )

        # What is on screen was drawn a little before it was grabbed.
        t_img = (s0.t_sim + s1.t_sim) / 2.0 - self.display_latency_s
        state = interpolate_state(s0, s1, t_img)
        rw = self.runway
        pos_enu = geodetic_to_enu(state.lat_deg, state.lon_deg, state.alt_m, rw.thr_lat, rw.thr_lon, rw.thr_elev_m)
        R_enu_body = rotation_body_to_enu(state.roll_deg, state.pitch_deg, state.heading_deg)
        labels = label_frame(pos_enu, R_enu_body, rw.corners_enu, self.K, self.R_body_cam, cam.offset_body,
                             cam.width_px, cam.height_px)
        if not labels.usable:
            self.dropped += 1
            return None

        record = FrameRecord(
            frame_id=frame_id, approach_id=approach_id, capture_mode="flown", t_sim=t_img,
            image_path=f"images/{frame_id}.png",
            lat=state.lat_deg, lon=state.lon_deg, alt_msl=state.alt_m,
            roll=state.roll_deg, pitch=state.pitch_deg, heading_true=state.heading_deg,
            pos_enu=pos_enu, R_enu_body=R_enu_body,
            K=self.K, R_body_cam=self.R_body_cam, cam_offset_body=cam.offset_body,
            corners_px=labels.corners_px, corners_visible=labels.corners_visible,
            mask_path=f"masks/{frame_id}.png",
            state_image_dt_s=(s1.t_sim - s0.t_sim) / 2.0,
            condition=self.condition, visibility_m=self.visibility_m, sun_elev_deg=self.sun_elev_deg,
        )
        self._writes.submit(self._write_outputs, record, img, labels.polygon_px)
        self.saved += 1
        return record

    def _write_outputs(self, record: FrameRecord, img: np.ndarray, polygon_px: np.ndarray) -> None:
        for rel, data in ((record.image_path, img),
                          (record.mask_path, render_mask(polygon_px, self.cam.width_px, self.cam.height_px))):
            path = self.dataset_dir / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(path), data, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise OSError(f"could not write {rel}")
        write_record(self.dataset_dir, record)

    def record(
        self,
        approach_id: str,
        keep_going: Callable[[FrameRecord | None, int], bool],
        fps: float = 10.0,
    ) -> list[FrameRecord]:
        """Grab frames at `fps` until keep_going(last_record, frames_requested) returns False."""
        period = 1.0 / fps
        records: list[FrameRecord] = []
        index = 0
        next_time = self._clock()
        while True:
            rec = self.grab_frame(f"{approach_id}-{index:05d}", approach_id)
            if rec is not None:
                records.append(rec)
            index += 1
            if not keep_going(rec, index):
                break
            next_time += period
            delay = next_time - self._clock()
            if delay > 0:
                self._sleep(delay)
            else:
                next_time = self._clock()  # fell behind: do not try to catch up with a burst
        return records

    def close(self) -> None:
        self._writes.close()
