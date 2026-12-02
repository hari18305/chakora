"""Placed-capture loop against an in-memory stand-in for FlightGear."""

import math
from pathlib import Path

import numpy as np
import pytest

from chakora.config import load_camera, load_runway
from chakora.dataset.records import read_records
from chakora.dataset.sampler import PoseSample, sample_poses
from chakora.sim.fg_capture import (
    CONDITIONS,
    CaptureError,
    PlacedCapture,
    WriteQueue,
    set_sun_elevation,
    wait_for_visibility,
)
from chakora.sim.fg_props import AircraftState

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
RUNWAY = load_runway(CONFIGS / "runway_votv.yaml")
CAM = load_camera(CONFIGS / "camera.yaml")


class FakeFG:
    """Dict-backed property tree with the parts of FGProps the capture loop uses."""

    def __init__(self):
        self.props = {
            "/sim/frame-number": 0.0, "/sim/sceneryloaded": "true", "/position/ground-elev-m": 12.15,
            "/sim/time/warp": 0.0, "/sim/time/elapsed-sec": 100.0, "/environment/visibility-m": 30000.0,
        }
        self.commands = []
        self.visibility_target = 30000.0

    def get(self, path):
        return str(self.props.get(path, ""))

    def get_float(self, path):
        if path == "/sim/frame-number":
            self.props[path] += 3  # frames keep being drawn between reads
        if path == "/sim/time/sun-angle-rad":
            # Sun elevation follows a sine over the day: +60 deg at warp 0, -60 deg twelve hours later.
            elev = 60.0 * math.cos(2 * math.pi * self.props["/sim/time/warp"] / 86400.0)
            return math.radians(90.0 - elev)
        if path == "/environment/visibility-m":
            # Visibility moves a third of the way to its target on every read.
            cur = self.props[path]
            self.props[path] = cur + (self.visibility_target - cur) / 3.0 if abs(self.visibility_target - cur) > 1 \
                else self.visibility_target
        return float(self.props[path])

    def get_bool(self, path):
        return str(self.props.get(path, "")).lower() in ("true", "1")

    def set(self, path, value):
        self.props[path] = value
        if path == "/environment/metar/data":
            vis = value.split()[3]
            self.visibility_target = float(vis) if vis.isdigit() else 30000.0

    def run(self, command, **args):
        self.commands.append(command)

    def place_aircraft(self, lat_deg, lon_deg, alt_ft, heading_deg, pitch_deg=0.0, roll_deg=0.0):
        self.props.update({"lat": lat_deg, "lon": lon_deg, "alt_ft": alt_ft, "hdg": heading_deg,
                           "pitch": pitch_deg, "roll": roll_deg})

    def read_state(self):
        p = self.props
        return AircraftState(lat_deg=p["lat"], lon_deg=p["lon"], alt_ft=p["alt_ft"], roll_deg=p["roll"],
                             pitch_deg=p["pitch"], heading_deg=p["hdg"], t_sim=p["/sim/time/elapsed-sec"])


def fake_grab(size=(CAM.height_px, CAM.width_px), value=90):
    def grab(fg, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"png")
        return np.full((*size, 3), value, dtype=np.uint8)
    return grab


def test_fg_screenshot_moves_the_file_and_dismisses_the_popup(tmp_path):
    import cv2

    from chakora.sim.fg_capture import fg_screenshot

    fg = FakeFG()
    shot_dir = tmp_path / "shots"
    shot_dir.mkdir()

    def run(command, **args):
        fg.commands.append((command, args))
        if command == "screen-capture":
            path = shot_dir / "fgfs-20261112101500.png"
            cv2.imwrite(str(path), np.full((4, 6, 3), 77, dtype=np.uint8))
            fg.props["/sim/paths/screenshot-last"] = path.as_posix()

    fg.run = run
    fg.props["/sim/paths/screenshot-last"] = (shot_dir / "fgfs-20261112101500.png").as_posix()  # same second
    img = fg_screenshot(fg, tmp_path / "images" / "frame.png")
    assert img.shape == (4, 6, 3) and int(img[0, 0, 0]) == 77
    assert (tmp_path / "images" / "frame.png").exists() and not list(shot_dir.iterdir())
    assert fg.commands == [("screen-capture", {}), ("clear-message", {"id": "msg"})]


def make_capture(tmp_path, **kwargs):
    kwargs.setdefault("grab", fake_grab())
    cap = PlacedCapture(FakeFG(), RUNWAY, CAM, tmp_path, sleep=lambda s: None, **kwargs)
    cap.setup()
    return cap


ON_PATH = PoseSample(dist_m=2000.0, lateral_m=0.0, height_m=2000.0 * math.tan(math.radians(3.0)),
                     roll_deg=0.0, pitch_deg=0.0, crab_deg=0.0)


def test_setup_configures_the_view_and_reads_the_threshold_height(tmp_path):
    cap = make_capture(tmp_path)
    props = cap.fg.props
    assert cap.thr_elev_m == pytest.approx(12.15)
    assert props["/sim/rendering/draw-mask/aircraft"] is False
    assert props["/sim/model/c172p/enable-fog-frost"] is False
    assert props["/sim/current-view/pitch-offset-deg"] == CAM.mount_pitch_deg
    assert props["/sim/current-view/field-of-view"] == CAM.hfov_deg
    assert Path(props["/sim/paths/screenshot-dir"]) == tmp_path.resolve()


def test_setup_places_corners_on_the_scenery_ground_and_records_them(tmp_path):
    import json

    cap = make_capture(tmp_path)
    near_left, near_right, far_right, far_left = cap.corners_enu
    # The fake ground is level at the threshold height, so the only drop is the Earth's curvature:
    # nothing at the near corners, about 0.7 m at the far end, 2993 m away.
    assert abs(near_left[2]) < 0.01 and abs(near_right[2]) < 0.01
    assert far_left[2] == pytest.approx(-0.70, abs=0.02) and far_right[2] == pytest.approx(-0.70, abs=0.02)
    assert np.linalg.norm(near_left - near_right) == pytest.approx(RUNWAY.label_width_m, abs=0.01)
    stored = json.loads((tmp_path / "runway.json").read_text(encoding="utf-8"))
    np.testing.assert_allclose(stored["corners_enu"], cap.corners_enu)
    assert stored["threshold"]["elev_m"] == pytest.approx(12.15)


def test_corners_follow_sloping_ground(tmp_path):
    fg = FakeFG()
    elevations = iter([12.15, 12.2, 12.1, 11.6, 11.5])  # threshold, then the four corners
    original = fg.get_float
    fg.get_float = lambda path: next(elevations) if path == "/position/ground-elev-m" else original(path)
    cap = PlacedCapture(fg, RUNWAY, CAM, tmp_path, grab=fake_grab(), sleep=lambda s: None)
    cap.setup()
    cap.close()
    assert cap.corners_enu[0, 2] == pytest.approx(0.05, abs=0.01)
    assert cap.corners_enu[2, 2] == pytest.approx(11.6 - 12.15 - 0.70, abs=0.03)
    assert cap.corners_enu[3, 2] == pytest.approx(11.5 - 12.15 - 0.70, abs=0.03)


def test_capture_on_the_glide_path_writes_image_mask_and_record(tmp_path):
    cap = make_capture(tmp_path)
    rec = cap.capture("day-0001-00000", "placed-day-0001", ON_PATH)
    cap.close()

    assert rec is not None and rec.capture_mode == "placed"
    assert rec.corners_visible.all()
    # On the 3 deg path with the -3 deg tilt, the threshold is at the image centre.
    np.testing.assert_allclose((rec.corners_px[0] + rec.corners_px[1]) / 2, [960.0, 540.0], atol=0.05)
    # The pose stored is the read-back state, in ENU from the threshold.
    assert np.hypot(rec.pos_enu[0], rec.pos_enu[1]) == pytest.approx(2000.0, abs=0.01)
    assert rec.pos_enu[2] == pytest.approx(ON_PATH.height_m, abs=0.01)
    assert rec.alt_msl == pytest.approx(12.15 + ON_PATH.height_m, abs=0.6)  # ENU up differs from MSL by curvature

    assert (tmp_path / rec.image_path).exists() and (tmp_path / rec.mask_path).exists()
    stored = read_records(tmp_path)
    assert [r.frame_id for r in stored] == ["day-0001-00000"]
    np.testing.assert_allclose(stored[0].corners_px, rec.corners_px)
    assert (cap.requested, cap.saved, cap.rejected) == (1, 1, [])
    assert cap.is_done("day-0001-00000") and not cap.is_done("day-0001-00001")


def test_frame_with_no_runway_in_view_is_rejected_and_leaves_no_files(tmp_path):
    cap = make_capture(tmp_path)
    looking_away = PoseSample(2000.0, 0.0, 105.0, 0.0, 0.0, crab_deg=180.0)
    assert cap.capture("day-0001-00007", "placed-day-0001", looking_away) is None
    cap.close()
    assert cap.rejected == ["day-0001-00007"]
    assert (cap.requested, cap.saved) == (1, 0)
    assert not list((tmp_path / "images").iterdir()) and not (tmp_path / "records").exists()


def test_wrong_frame_size_stops_the_capture(tmp_path):
    cap = make_capture(tmp_path, grab=fake_grab((1051, 1920)))
    with pytest.raises(CaptureError, match="1920x1051"):
        cap.capture("day-0001-00000", "placed-day-0001", ON_PATH)
    cap.close()


def test_black_frame_stops_the_capture_and_leaves_nothing_behind(tmp_path):
    cap = make_capture(tmp_path, grab=fake_grab(value=0))
    with pytest.raises(CaptureError, match="completely black"):
        cap.capture("day-0001-00000", "placed-day-0001", ON_PATH)
    cap.close()
    assert not list((tmp_path / "images").iterdir()) and not (tmp_path / "records").exists()
    assert cap.saved == 0 and not cap.is_done("day-0001-00000")


def test_capture_before_setup_is_an_error(tmp_path):
    cap = PlacedCapture(FakeFG(), RUNWAY, CAM, tmp_path, grab=fake_grab(), sleep=lambda s: None)
    with pytest.raises(CaptureError, match="setup"):
        cap.capture("x", "y", ON_PATH)
    cap.close()


def test_a_sampled_batch_is_all_labelled_inside_the_image(tmp_path):
    cap = make_capture(tmp_path)
    records = [cap.capture(f"day-0002-{i:05d}", "placed-day-0002", s) for i, s in enumerate(sample_poses(40, 2))]
    cap.close()
    saved = [r for r in records if r is not None]
    assert len(saved) == cap.saved == 40 - len(cap.rejected)
    assert len(saved) >= 36  # the corridor keeps the runway in view almost always
    assert len(read_records(tmp_path)) == len(saved)


def test_condition_sets_weather_and_records_what_the_sim_reports(tmp_path):
    cap = make_capture(tmp_path)
    cap.set_condition("fog", visibility_m=2500.0)
    assert "2500 BR" in cap.fg.props["/environment/metar/data"]
    assert cap.visibility_m == pytest.approx(2500.0, rel=0.02)
    assert cap.sun_elev_deg == pytest.approx(CONDITIONS["fog"].sun_elev_deg, abs=0.5)
    rec = cap.capture("fog-0001-00000", "placed-fog-0001", ON_PATH)
    cap.close()
    assert rec.condition == "fog" and rec.visibility_m == cap.visibility_m


def test_sun_is_held_still_while_the_sim_clock_runs(tmp_path):
    cap = make_capture(tmp_path)
    cap.set_condition("dusk")
    warp0 = cap.fg.props["/sim/time/warp"]
    cap.fg.props["/sim/time/elapsed-sec"] += 3600.0  # an hour of capture later
    cap.capture("dusk-0001-00000", "placed-dusk-0001", ON_PATH)
    cap.close()
    assert cap.fg.props["/sim/time/warp"] == pytest.approx(warp0 - 3600.0, abs=1.0)


def test_visibility_can_change_within_a_condition(tmp_path):
    cap = make_capture(tmp_path)
    cap.set_condition("fog", visibility_m=4000.0)
    warp = cap.fg.props["/sim/time/warp"]
    cap.set_visibility(1200.0)
    cap.close()
    assert cap.visibility_m == pytest.approx(1200.0, rel=0.02)
    assert cap.fg.props["/sim/time/warp"] == warp  # the sun was not searched for again


def test_rain_condition_turns_precipitation_rendering_on(tmp_path):
    cap = make_capture(tmp_path)
    cap.set_condition("rain")
    assert cap.fg.props["/sim/rendering/precipitation-enable"] is True
    cap.set_condition("day")
    assert cap.fg.props["/sim/rendering/precipitation-enable"] is False
    cap.close()


@pytest.mark.parametrize("target", [55.0, 10.0, -2.0, -30.0])
def test_set_sun_elevation_reaches_the_target_on_the_setting_side(target):
    fg = FakeFG()
    reached = set_sun_elevation(fg, target, wait_s=0.0)
    assert reached == pytest.approx(target, abs=0.5)
    assert 0 < fg.props["/sim/time/warp"] < 43200  # between the day's peak and trough: the sun is going down


def test_set_sun_elevation_rejects_an_impossible_target():
    with pytest.raises(CaptureError, match="never reaches"):
        set_sun_elevation(FakeFG(), 80.0, wait_s=0.0)


def test_wait_for_visibility_returns_once_it_stops_moving():
    fg = FakeFG()
    fg.visibility_target = 1500.0
    assert wait_for_visibility(fg, sleep=lambda s: None) == pytest.approx(1500.0, rel=0.02)


def test_write_queue_runs_jobs_and_reports_failures(tmp_path):
    q = WriteQueue()
    for i in range(20):
        q.submit((tmp_path / f"{i}.txt").write_text, "x")
    q.close()
    assert len(list(tmp_path.iterdir())) == 20

    q = WriteQueue()
    q.submit((tmp_path / "missing_dir" / "a.txt").write_text, "x")
    with pytest.raises(CaptureError, match="background write"):
        q.close()


def test_write_queue_is_bounded_and_can_use_several_workers(tmp_path):
    import threading
    import time

    gate = threading.Event()
    done = []
    q = WriteQueue(maxsize=2, workers=2)
    for i in range(4):  # two running, two waiting: the queue is now full
        q.submit(lambda i=i: (gate.wait(), done.append(i)))

    blocked = threading.Thread(target=q.submit, args=(done.append, 99), daemon=True)
    blocked.start()
    time.sleep(0.2)
    assert blocked.is_alive()  # submit is waiting for room, not growing the queue
    gate.set()
    blocked.join(timeout=5)
    assert not blocked.is_alive()
    q.close()
    assert sorted(done) == [0, 1, 2, 3, 99]


# --- run_batch ---------------------------------------------------------------

def test_run_batch_captures_a_prefix_and_resumes(tmp_path):
    from chakora.sim.fg_capture import run_batch

    cap = make_capture(tmp_path)
    first = run_batch(cap, "day", 7, n=100, limit=12, log=lambda m: None)
    assert first["requested"] == 12 and first["skipped"] == 0
    assert first["saved"] + first["rejected"] == 12

    again = run_batch(cap, "day", 7, n=100, limit=12, log=lambda m: None)
    assert again == {"requested": 0, "saved": 0, "rejected": 0, "skipped": 12, "complete": True}

    more = run_batch(cap, "day", 7, n=100, limit=20, log=lambda m: None)
    assert more["requested"] == 8 and more["skipped"] == 12
    cap.close()

    records = read_records(tmp_path)
    assert all(r.approach_id == "placed-day-0007" for r in records)
    assert len(records) == first["saved"] + more["saved"]
    # The prefix is the start of the full batch: frame 3 is pose 3 of sample_poses(100, 7).
    by_id = {r.frame_id: r for r in records}
    want = sample_poses(100, 7)[3]
    got = by_id["day-0007-00003"]
    assert np.hypot(got.pos_enu[0], got.pos_enu[1]) == pytest.approx(np.hypot(want.dist_m, want.lateral_m), abs=0.05)
    assert got.roll == pytest.approx(want.roll_deg)


def test_run_batch_stops_at_its_frame_budget_and_continues_later(tmp_path):
    from chakora.sim.fg_capture import run_batch

    cap = make_capture(tmp_path)
    first = run_batch(cap, "day", 8, n=60, limit=30, log=lambda m: None, max_new=10)
    assert first["requested"] == 10 and first["complete"] is False
    second = run_batch(cap, "day", 8, n=60, limit=30, log=lambda m: None, max_new=10)
    assert second["requested"] == 10 and second["skipped"] == 10 and second["complete"] is False
    third = run_batch(cap, "day", 8, n=60, limit=30, log=lambda m: None, max_new=10)
    assert third["requested"] == 10 and third["skipped"] == 20 and third["complete"] is True
    cap.close()
    assert len(read_records(tmp_path)) + len(cap.rejected) == 30


def test_run_batch_changes_visibility_every_block_in_fog(tmp_path):
    from chakora.sim.fg_capture import run_batch

    cap = make_capture(tmp_path)
    seen = []
    original_set = cap.fg.set

    def spy(path, value):
        if path == "/environment/metar/data":
            seen.append(value)
        original_set(path, value)

    cap.fg.set = spy
    run_batch(cap, "fog", 9, n=40, limit=15, block=5, log=lambda m: None)
    cap.close()
    assert len(seen) == 3 and len(set(seen)) == 3
    for metar in seen:
        assert 1000 <= int(metar.split()[3]) <= 5000
    assert {r.condition for r in read_records(tmp_path)} == {"fog"}
    assert len({r.visibility_m for r in read_records(tmp_path)}) == 3


def test_run_batch_sets_a_clear_condition_only_once(tmp_path):
    from chakora.sim.fg_capture import run_batch

    cap = make_capture(tmp_path)
    seen = []
    original_set = cap.fg.set
    cap.fg.set = lambda path, value: (seen.append(path), original_set(path, value))[1]
    run_batch(cap, "night", 11, n=40, limit=15, block=5, log=lambda m: None)
    cap.close()
    assert seen.count("/environment/metar/data") == 1


def test_rejections_are_remembered_across_sessions(tmp_path):
    cap = make_capture(tmp_path)
    looking_away = PoseSample(2000.0, 0.0, 105.0, 0.0, 0.0, crab_deg=180.0)
    assert cap.capture("day-0001-00007", "placed-day-0001", looking_away) is None
    cap.close()
    assert (tmp_path / "rejected.txt").read_text(encoding="utf-8").split() == ["day-0001-00007"]

    resumed = make_capture(tmp_path)
    assert resumed.is_done("day-0001-00007")
    assert not resumed.is_done("day-0001-00008")
    resumed.close()
