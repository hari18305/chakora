"""Placed-pose capture from FlightGear (BUILD_PLAN Phase 1).

For each sampled pose: set position and attitude, wait for the render to settle,
take a screenshot, read the state back, label the frame from the READ-BACK
state, and write the image, mask and record. FlightGear must be running with
the flight model off (--fdm=null); see scripts/capture_placed.py for the launch
command.

Things learned in the spike that this module depends on:
  - With --fdm=null the state reads back exactly as set.
  - Time of day is set through /sim/time/warp; weather through a METAR string.
    Visibility then drifts to its new value over several seconds.
  - A windowed 1920x1080 request loses the title bar's height, so capture
    switches FlightGear to fullscreen and back.
  - A minimized window gives all-black screenshots of the right size.
  - Each screenshot raises a pop-up that would be in the next frame unless dismissed.
"""

from __future__ import annotations

import json
import math
import queue
import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pymap3d

from chakora.config import CameraConfig, RunwayConfig
from chakora.dataset.labels import label_frame, render_mask
from chakora.dataset.records import record_path, write_record
from chakora.dataset.sampler import PoseSample, sample_poses, sample_to_pose
from chakora.geometry.camera import intrinsics_from_fov
from chakora.geometry.frames import geodetic_to_enu, rotation_body_to_enu, rotation_camera_to_body
from chakora.geometry.runway import runway_axis_enu, runway_corners_enu
from chakora.pose.guidance import ApproachGeometry
from chakora.types import FrameRecord

FT = 0.3048
BLANK_MAX = 8  # a frame whose brightest pixel is below this was not rendered at all


@dataclass(frozen=True)
class ConditionSpec:
    """How to put FlightGear into one capture condition."""

    sun_elev_deg: float  # target sun elevation; negative is below the horizon
    metar: str  # weather, as a METAR string with {vis} for the visibility group
    visibility_m: tuple[float, float]  # range the reported visibility is drawn from
    rain: bool = False


# METAR visibility is four digits of metres; 9999 means 10 km or more.
CONDITIONS: dict[str, ConditionSpec] = {
    "day": ConditionSpec(55.0, "XXXX 012345Z 00000KT 30SM SKC 30/20 A2992", (30000.0, 30000.0)),
    "dusk": ConditionSpec(-2.0, "XXXX 012345Z 00000KT 30SM SKC 26/20 A2992", (30000.0, 30000.0)),
    "night": ConditionSpec(-30.0, "XXXX 012345Z 00000KT 30SM SKC 24/20 A2992", (30000.0, 30000.0)),
    "fog": ConditionSpec(55.0, "XXXX 012345Z 00000KT {vis:04d} BR OVC003 22/22 Q1013", (1000.0, 5000.0)),
    "rain": ConditionSpec(55.0, "XXXX 012345Z 00000KT {vis:04d} RA OVC015 24/22 Q1008", (4000.0, 8000.0), rain=True),
}


class CaptureError(RuntimeError):
    """FlightGear did not do what the capture needed."""


class WriteQueue:
    """Runs file writes on background threads so the capture step does not wait on the disk.

    The queue is bounded: when `maxsize` jobs are waiting, submit() blocks until one finishes.
    Without that, frames arriving faster than they can be written pile up in memory without
    limit (a 1920x1080 frame is 6 MB). Errors are kept and re-raised by close(), so a failed
    write cannot pass unnoticed.
    """

    def __init__(self, maxsize: int = 32, workers: int = 1) -> None:
        self._queue: queue.Queue = queue.Queue(maxsize=maxsize)
        self._errors: list[BaseException] = []
        self._threads = [threading.Thread(target=self._drain, daemon=True) for _ in range(workers)]
        for thread in self._threads:
            thread.start()

    def _drain(self) -> None:
        while True:
            job = self._queue.get()
            if job is None:
                return
            fn, args = job
            try:
                fn(*args)
            except BaseException as e:  # noqa: BLE001 - reported from close()
                self._errors.append(e)

    def submit(self, fn: Callable, *args) -> None:
        self._queue.put((fn, args))

    def close(self) -> None:
        for _ in self._threads:
            self._queue.put(None)
        for thread in self._threads:
            thread.join()
        if self._errors:
            raise CaptureError(f"{len(self._errors)} background write(s) failed; first: {self._errors[0]!r}")


def sun_elevation_deg(fg) -> float:
    """Sun elevation above the horizon at the aircraft, from FlightGear's own ephemeris."""
    return 90.0 - math.degrees(fg.get_float("/sim/time/sun-angle-rad"))


def set_sun_elevation(fg, target_deg: float, tolerance_deg: float = 0.5, wait_s: float = 0.4,
                      sleep: Callable[[float], None] = time.sleep) -> float:
    """Shift FlightGear's clock so the sun sits at target_deg, on the afternoon (setting) side.

    Scans a day of clock offsets for where the elevation crosses the target while
    falling, then bisects. Returns the elevation reached.
    """

    def elevation_at(warp: float) -> float:
        fg.set("/sim/time/warp", int(round(warp)))
        sleep(wait_s)
        return sun_elevation_deg(fg)

    base = fg.get_float("/sim/time/warp")
    step = 1800.0
    warps = [base + i * step for i in range(49)]
    elevs = [elevation_at(w) for w in warps]
    if not min(elevs) - tolerance_deg <= target_deg <= max(elevs) + tolerance_deg:
        raise CaptureError(f"sun never reaches {target_deg} deg here today (range {min(elevs):.1f}..{max(elevs):.1f})")

    lo = hi = None
    for i in range(len(warps) - 1):
        if elevs[i] >= target_deg >= elevs[i + 1]:  # falling through the target
            lo, hi = warps[i], warps[i + 1]
            break
    if lo is None:  # target is at the day's peak or trough: take the closest scanned point
        best = int(np.argmin(np.abs(np.array(elevs) - target_deg)))
        return elevation_at(warps[best])

    for _ in range(12):
        mid = (lo + hi) / 2.0
        elev = elevation_at(mid)
        if abs(elev - target_deg) <= tolerance_deg:
            return elev
        if elev > target_deg:
            lo = mid
        else:
            hi = mid
    return elevation_at((lo + hi) / 2.0)


def wait_for_visibility(fg, timeout_s: float = 90.0, poll_s: float = 2.0, sleep=time.sleep) -> float:
    """Wait until the reported visibility stops drifting; returns it in metres."""
    previous = fg.get_float("/environment/visibility-m")
    deadline = time.time() + timeout_s
    while True:
        sleep(poll_s)
        current = fg.get_float("/environment/visibility-m")
        if abs(current - previous) <= 0.01 * max(current, 1.0):
            return current
        if time.time() > deadline:
            raise CaptureError(f"visibility still changing after {timeout_s} s ({previous:.0f} -> {current:.0f} m)")
        previous = current


def fg_screenshot(fg, dest: Path, timeout_s: float = 20.0) -> np.ndarray:
    """Ask FlightGear for a screenshot, move it to dest, and return the image (BGR)."""
    # FlightGear names screenshots by the clock second, so two taken within a second get the same
    # name. Clearing the property first makes "a new one was written" detectable either way.
    fg.set("/sim/paths/screenshot-last", "")
    fg.run("screen-capture")
    deadline = time.time() + timeout_s
    while True:
        last = fg.get("/sim/paths/screenshot-last")
        if last and Path(last).exists():
            break
        if time.time() > deadline:
            raise CaptureError("FlightGear did not write a screenshot")
        time.sleep(0.1)
    # The file appears before it is complete: wait until it decodes.
    while True:
        img = cv2.imread(last)
        if img is not None:
            break
        if time.time() > deadline:
            raise CaptureError(f"screenshot {last} could not be read")
        time.sleep(0.1)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(last, dest)
    # FlightGear announces every screenshot with a pop-up that stays on screen for 3 s, which is
    # long enough to appear in the next frame. Dismiss it now; the next settle draws it away.
    fg.run("clear-message", id="msg")
    return img


def setup_camera_view(fg, cam: CameraConfig) -> None:
    """Hide the aircraft and put FlightGear's eye where the camera config says, with its mount angles."""
    fg.set("/sim/rendering/draw-mask/aircraft", False)
    fg.set("/sim/model/c172p/enable-fog-frost", False)  # stops on-screen cabin temperature warnings
    # FlightGear view offsets are right, up, back; the config's are forward, right, down.
    fg.set("/sim/current-view/x-offset-m", float(cam.mount_offset_body_m[1]))
    fg.set("/sim/current-view/y-offset-m", float(-cam.mount_offset_body_m[2]))
    fg.set("/sim/current-view/z-offset-m", float(-cam.mount_offset_body_m[0]))
    fg.set("/sim/current-view/roll-offset-deg", 0.0)
    fg.set("/sim/current-view/heading-offset-deg", -cam.mount_yaw_deg)  # FlightGear: positive looks left
    fg.set("/sim/current-view/pitch-offset-deg", cam.mount_pitch_deg)
    fg.set("/sim/current-view/field-of-view", cam.hfov_deg)


class PlacedCapture:
    """Captures labelled frames at sampled poses into a dataset directory.

    After setup(), corners_enu holds the runway corners at the ground heights the scenery reports,
    and the same values are written to <dataset>/runway.json for anything that later needs the
    3D corners the labels were made from.
    """

    def __init__(
        self,
        fg,
        runway: RunwayConfig,
        cam: CameraConfig,
        dataset_dir: Path,
        settle_frames: int = 8,
        grab: Callable[[object, Path], np.ndarray] = fg_screenshot,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.fg = fg
        self.runway = runway
        self.cam = cam
        self.dataset_dir = Path(dataset_dir)
        self.settle_frames = settle_frames
        self._grab = grab
        self._sleep = sleep

        self.corners_enu = runway_corners_enu(runway)
        self.geom = ApproachGeometry.from_corners(self.corners_enu)
        self.K = intrinsics_from_fov(cam.width_px, cam.height_px, cam.hfov_deg)
        self.R_body_cam = rotation_camera_to_body(cam.mount_pitch_deg, cam.mount_yaw_deg)

        end = runway.landing_end
        east, north, _ = runway_axis_enu(runway) * end.displaced_threshold_m
        lat, lon, _ = pymap3d.enu2geodetic(east, north, 0.0, end.latitude_deg, end.longitude_deg, 0.0)
        self.thr_lat, self.thr_lon = float(lat), float(lon)
        self.thr_elev_m: float | None = None

        self.condition = "day"
        self.visibility_m = float("nan")
        self.sun_elev_deg = float("nan")
        self.requested = 0
        self.saved = 0
        self.rejected: list[str] = []  # rejected in this session
        # Rejections are kept on disk too, so a resumed capture does not retry them and the
        # requested-versus-saved audit can be made from the dataset directory alone.
        self._rejected_path = self.dataset_dir / "rejected.txt"
        self._rejected_before: set[str] = set()
        self._saved_now: set[str] = set()  # saved this session; their records may still be in the write queue
        if self._rejected_path.exists():
            self._rejected_before = set(self._rejected_path.read_text(encoding="utf-8").split())
        self._warp0: float | None = None
        self._t0 = 0.0
        self._writes = WriteQueue()

    # --- setup --------------------------------------------------------------

    def setup(self) -> None:
        """Put the eye at the aircraft reference point with the camera mount, and find the threshold height."""
        fg, cam = self.fg, self.cam
        (self.dataset_dir / "images").mkdir(parents=True, exist_ok=True)
        (self.dataset_dir / "masks").mkdir(parents=True, exist_ok=True)
        fg.set("/sim/paths/screenshot-dir", self.dataset_dir.resolve().as_posix())
        setup_camera_view(fg, cam)

        # The ENU origin height is the ground under the threshold in this scenery.
        self.thr_elev_m = self._ground_elevation(self.thr_lat, self.thr_lon)

        # The runway is neither flat nor on the ENU tangent plane: the far end sits lower in the
        # scenery and the Earth curves away. Read the ground height under each corner and place
        # the corner there, so labels match what is drawn.
        probed = []
        for east, north, _ in runway_corners_enu(self.runway):
            lat, lon, _ = pymap3d.enu2geodetic(east, north, 0.0, self.thr_lat, self.thr_lon, self.thr_elev_m)
            elev = self._ground_elevation(float(lat), float(lon))
            probed.append(geodetic_to_enu(float(lat), float(lon), elev, self.thr_lat, self.thr_lon, self.thr_elev_m))
        self.corners_enu = np.array(probed)
        self.geom = ApproachGeometry.from_corners(self.corners_enu)
        (self.dataset_dir / "runway.json").write_text(json.dumps({
            "airport": self.runway.airport,
            "landing_end": self.runway.landing_end.ident,
            "threshold": {"lat_deg": self.thr_lat, "lon_deg": self.thr_lon, "elev_m": self.thr_elev_m},
            "corners_enu": self.corners_enu.tolist(),
            "corner_order": ["near_left", "near_right", "far_right", "far_left"],
            "label_width_m": self.runway.label_width_m,
        }, indent=2), encoding="utf-8")

    def _ground_elevation(self, lat_deg: float, lon_deg: float) -> float:
        """Scenery ground height (m MSL) under a point."""
        self.fg.place_aircraft(lat_deg, lon_deg, 1000.0, 0.0)
        self._settle()
        return self.fg.get_float("/position/ground-elev-m")

    def set_condition(self, name: str, visibility_m: float | None = None) -> None:
        """Set time of day and weather. visibility_m defaults to the middle of the condition's range."""
        spec = CONDITIONS[name]
        if visibility_m is None:
            visibility_m = sum(spec.visibility_m) / 2.0
        self.sun_elev_deg = set_sun_elevation(self.fg, spec.sun_elev_deg, sleep=self._sleep)
        # Remember the clock offset and when it was set, so capture() can hold the sun still.
        self._warp0 = self.fg.get_float("/sim/time/warp")
        self._t0 = self.fg.get_float("/sim/time/elapsed-sec")
        self.condition = name
        self.set_visibility(visibility_m)

    def set_visibility(self, visibility_m: float) -> None:
        """Change the weather's visibility within the current condition."""
        spec = CONDITIONS[self.condition]
        self.fg.set("/sim/rendering/precipitation-enable", spec.rain)
        self.fg.set("/environment/metar/data", spec.metar.format(vis=int(min(visibility_m, 9999))))
        self.visibility_m = wait_for_visibility(self.fg, sleep=self._sleep)

    # --- capture ------------------------------------------------------------

    def _settle(self) -> None:
        """Wait for the scenery to load and for a few frames to be drawn at the new pose."""
        fg = self.fg
        deadline = time.time() + 120.0
        start = fg.get_float("/sim/frame-number")
        while True:
            self._sleep(0.05)
            loaded = fg.get_bool("/sim/sceneryloaded")
            if loaded and fg.get_float("/sim/frame-number") - start >= self.settle_frames:
                return
            if not loaded:
                start = fg.get_float("/sim/frame-number")  # count frames only once the scenery is in
            if time.time() > deadline:
                raise CaptureError("scenery did not settle within 120 s")

    def is_done(self, frame_id: str) -> bool:
        """True when the frame was already captured, or already rejected for having no runway in view."""
        return (frame_id in self._saved_now or record_path(self.dataset_dir, frame_id).exists()
                or frame_id in self._rejected_before or frame_id in self.rejected)

    def capture(self, frame_id: str, approach_id: str, sample: PoseSample) -> FrameRecord | None:
        """Capture one frame. Returns None when the runway is not usefully in view (logged in rejected)."""
        if self.thr_elev_m is None:
            raise CaptureError("call setup() first")
        self.requested += 1
        fg, cam = self.fg, self.cam

        want_enu, roll, pitch, heading = sample_to_pose(sample, self.geom)
        lat, lon, alt = pymap3d.enu2geodetic(*want_enu, self.thr_lat, self.thr_lon, self.thr_elev_m)
        fg.place_aircraft(float(lat), float(lon), float(alt) / FT, heading, pitch, roll)
        self._settle()

        image_rel = f"images/{frame_id}.png"
        img = self._grab(fg, self.dataset_dir / image_rel)
        state = fg.read_state()
        if self._warp0 is not None:
            # The sim clock keeps running; wind the offset back by the same amount so the sun stays put.
            fg.set("/sim/time/warp", int(round(self._warp0 - (state.t_sim - self._t0))))
        if img.shape[:2] != (cam.height_px, cam.width_px):
            raise CaptureError(
                f"frame is {img.shape[1]}x{img.shape[0]}, camera config is {cam.width_px}x{cam.height_px}"
            )
        if int(img.max()) < BLANK_MAX:
            # Even a night frame has sky glow and lights. All-black means nothing was drawn.
            (self.dataset_dir / image_rel).unlink(missing_ok=True)
            raise CaptureError(
                f"{frame_id} is completely black: FlightGear is not drawing. Its window is probably "
                "minimized (fullscreen windows minimize when they lose focus). Restore it and re-run."
            )

        # Label from the state FlightGear reports, not the one requested.
        pos_enu = geodetic_to_enu(state.lat_deg, state.lon_deg, state.alt_m,
                                  self.thr_lat, self.thr_lon, self.thr_elev_m)
        R_enu_body = rotation_body_to_enu(state.roll_deg, state.pitch_deg, state.heading_deg)
        labels = label_frame(pos_enu, R_enu_body, self.corners_enu, self.K, self.R_body_cam,
                             cam.offset_body, cam.width_px, cam.height_px)
        if not labels.usable:
            self.rejected.append(frame_id)
            with open(self._rejected_path, "a", encoding="utf-8") as f:
                f.write(frame_id + "\n")
            (self.dataset_dir / image_rel).unlink(missing_ok=True)
            return None

        mask_rel = f"masks/{frame_id}.png"
        record = FrameRecord(
            frame_id=frame_id, approach_id=approach_id, capture_mode="placed", t_sim=state.t_sim,
            image_path=image_rel,
            lat=state.lat_deg, lon=state.lon_deg, alt_msl=state.alt_m,
            roll=state.roll_deg, pitch=state.pitch_deg, heading_true=state.heading_deg,
            pos_enu=pos_enu, R_enu_body=R_enu_body,
            K=self.K, R_body_cam=self.R_body_cam, cam_offset_body=cam.offset_body,
            corners_px=labels.corners_px, corners_visible=labels.corners_visible, mask_path=mask_rel,
            condition=self.condition, visibility_m=self.visibility_m, sun_elev_deg=self.sun_elev_deg,
        )
        self._writes.submit(self._write_outputs, record, labels.polygon_px)
        self.saved += 1
        self._saved_now.add(frame_id)
        return record

    def _write_outputs(self, record: FrameRecord, polygon_px: np.ndarray) -> None:
        mask = render_mask(polygon_px, self.cam.width_px, self.cam.height_px)
        if not cv2.imwrite(str(self.dataset_dir / record.mask_path), mask):
            raise OSError(f"could not write {record.mask_path}")
        write_record(self.dataset_dir, record)  # last, so a record always has its image and mask

    def close(self) -> None:
        """Finish pending writes; raises if any failed."""
        self._writes.close()


def frame_id_for(condition: str, seed: int, index: int) -> str:
    return f"{condition}-{seed:04d}-{index:05d}"


def approach_id_for(condition: str, seed: int) -> str:
    """Placed frames from one sampler seed form one 'approach': the unit that splits are made on."""
    return f"placed-{condition}-{seed:04d}"


def run_batch(
    cap: PlacedCapture,
    condition: str,
    seed: int,
    n: int,
    limit: int | None = None,
    block: int = 50,
    log: Callable[[str], None] = print,
    max_new: int | None = None,
) -> dict:
    """Capture one batch: the poses of sampler seed `seed`, in one condition.

    Frames already captured or already rejected are skipped, so a batch can be stopped and re-run.
    `limit` captures only the first `limit` poses of the batch; because the sample order is fixed by
    (n, seed), a later run with a larger limit continues the same batch.

    For fog and rain the visibility changes every `block` frames, drawn from the condition's range
    with a seeded generator.

    `max_new` stops the call after that many new frames have been attempted, leaving the rest of
    the batch for a later call. FlightGear slows down after an hour or so of capture, so long
    datasets are captured in chunks with a restart in between.

    Returns counts for this call: requested, saved, rejected, skipped, and complete (False when
    max_new stopped it early).
    """
    spec = CONDITIONS[condition]
    samples = sample_poses(n, seed)
    count = n if limit is None else min(limit, n)
    approach_id = approach_id_for(condition, seed)
    vis_rng = np.random.default_rng([seed, 99])
    before = (cap.requested, cap.saved, len(cap.rejected))
    skipped = 0
    condition_set = False
    complete = True
    t0 = time.time()

    for i in range(count):
        if i % block == 0:
            vis = float(vis_rng.uniform(*spec.visibility_m))  # drawn every block so resuming keeps the sequence
            if not all(cap.is_done(frame_id_for(condition, seed, j)) for j in range(i, min(i + block, count))):
                if not condition_set:
                    cap.set_condition(condition, vis)
                    condition_set = True
                elif spec.visibility_m[0] != spec.visibility_m[1]:
                    cap.set_visibility(vis)
                log(f"[{condition} seed {seed}] {i}/{count}: sun {cap.sun_elev_deg:.1f} deg, "
                    f"visibility {cap.visibility_m:.0f} m, {time.time() - t0:.0f} s")
        frame_id = frame_id_for(condition, seed, i)
        if cap.is_done(frame_id):
            skipped += 1
            continue
        if max_new is not None and cap.requested - before[0] >= max_new:
            complete = False
            break
        cap.capture(frame_id, approach_id, samples[i])

    return {
        "requested": cap.requested - before[0],
        "saved": cap.saved - before[1],
        "rejected": len(cap.rejected) - before[2],
        "skipped": skipped,
        "complete": complete,
    }
