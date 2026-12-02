"""Phase 1: record one flown approach from FlightGear, in real time.

Unlike placed capture this needs the real flight model. Start FlightGear in the air on final
(run from PowerShell or cmd):

    fgfs.exe --aircraft=c172p --state=auto --lat=8.5333 --lon=76.8705 --altitude=1500
             --heading=136 --vc=70 --props=socket,bi,100,,5401,tcp
             --geometry=1920x1080 --fov=50 --timeofday=noon --enable-terrasync
             --disable-ai-traffic --disable-real-weather-fetch --disable-sound
             --prop:/sim/menubar/visibility=false --prop:/sim/model/c172p/enable-fog-frost=false

Then:

    python scripts/capture_flown.py --dataset data/v1 --approach 1

The dataset must already hold runway.json, which placed capture writes: flown frames are
labelled against the same 3D runway. The script repositions the aircraft to the start of the
approach (with a seeded offset), flies it down the glide path with a simple controller that
steers from the true state, grabs the screen at about 10 Hz and logs the state stream. It
stops at --stop-height above the threshold; there is no flare or landing.

FlightGear goes fullscreen and must stay in front: frames are grabbed from the screen.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pymap3d

from chakora.config import load_camera
from chakora.control.approach import ApproachController
from chakora.dataset.records import build_table
from chakora.geometry.frames import geodetic_to_enu
from chakora.pose.guidance import ApproachGeometry
from chakora.sim.fg_capture import setup_camera_view, sun_elevation_deg
from chakora.sim.fg_flown import FlownRecorder, RunwayFrame, StateStream, write_stream
from chakora.sim.fg_props import FGProps
from chakora.sim.screen import ScreenGrabber
from chakora.sim.window import restore_window

REPO_ROOT = Path(__file__).resolve().parents[1]
FT = 0.3048
KT = 0.514444


def reposition(fg, runway: RunwayFrame, geom: ApproachGeometry, dist_m: float, right_m: float, above_m: float,
               heading_offset_deg: float, speed_kt: float) -> None:
    """Put the aircraft in the air at the start of the approach and let the flight model re-trim."""
    height = dist_m * np.tan(np.radians(geom.glide_path_deg)) + above_m
    enu = geom.threshold_enu - dist_m * geom.axis_enu + right_m * geom.right_enu + np.array([0.0, 0.0, height])
    lat, lon, alt = pymap3d.enu2geodetic(*enu, runway.thr_lat, runway.thr_lon, runway.thr_elev_m)
    heading = (np.degrees(np.arctan2(geom.axis_enu[0], geom.axis_enu[1])) + heading_offset_deg) % 360.0
    for path, value in [
        ("/sim/presets/latitude-deg", float(lat)), ("/sim/presets/longitude-deg", float(lon)),
        ("/sim/presets/altitude-ft", float(alt) / FT), ("/sim/presets/heading-deg", float(heading)),
        ("/sim/presets/airspeed-kt", float(speed_kt)), ("/sim/presets/glideslope-deg", -geom.glide_path_deg),
        ("/sim/presets/airport-id", ""), ("/sim/presets/runway", ""), ("/sim/presets/parkpos", ""),
        ("/sim/presets/onground", False), ("/sim/presets/trim", True),
    ]:
        fg.set(path, value)
    fg.run("reposition")


def wait_until_flying(fg, timeout_s: float = 90.0) -> None:
    deadline = time.time() + timeout_s
    time.sleep(2.0)
    while not (fg.get_bool("/sim/fdm-initialized") and fg.get_bool("/sim/sceneryloaded")):
        if time.time() > deadline:
            raise RuntimeError("flight model did not come back after repositioning")
        time.sleep(0.5)
    time.sleep(2.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--approach", type=int, required=True, help="approach number; also seeds the start offsets")
    ap.add_argument("--condition", default="day", help="label only; set the weather before starting")
    ap.add_argument("--start-dist", type=float, default=6000.0, help="metres before the threshold")
    ap.add_argument("--stop-height", type=float, default=15.0, help="stop this many metres above the threshold")
    ap.add_argument("--speed", type=float, default=70.0, help="approach speed, knots")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--max-seconds", type=float, default=400.0)
    ap.add_argument("--no-reposition", action="store_true", help="fly from wherever the aircraft is now")
    ap.add_argument("--port", type=int, default=5401)
    args = ap.parse_args()

    cam = load_camera(REPO_ROOT / "configs" / "camera.yaml")
    runway_json = args.dataset / "runway.json"
    if not runway_json.exists():
        ap.error(f"{runway_json} not found: run placed capture into this dataset first")
    runway = RunwayFrame.from_json(json.loads(runway_json.read_text(encoding="utf-8")))
    geom = ApproachGeometry.from_corners(runway.corners_enu)
    approach_id = f"flown-{args.condition}-{args.approach:04d}"

    # Seeded start offsets, so every approach has to capture the centreline and the glide path.
    rng = np.random.default_rng([args.approach, 7])
    right_m, above_m, heading_off = rng.uniform(-150.0, 150.0), rng.uniform(-40.0, 40.0), rng.uniform(-8.0, 8.0)

    controller = ApproachController(geom, target_speed_kt=args.speed)
    last = {"t": None}

    with FGProps(port=args.port, timeout_s=30.0) as fg, FGProps(port=args.port, timeout_s=30.0) as fg_ctrl:
        restore_window()
        time.sleep(1.0)
        went_fullscreen = False
        if not fg.get_bool("/sim/startup/fullscreen"):
            fg.run("toggle-fullscreen")
            time.sleep(3.0)
            went_fullscreen = True
        setup_camera_view(fg, cam)
        if not args.no_reposition:
            print(f"repositioning: {args.start_dist:.0f} m out, {right_m:+.0f} m right, {above_m:+.0f} m above path, "
                  f"heading {heading_off:+.1f} deg", flush=True)
            reposition(fg, runway, geom, args.start_dist, right_m, above_m, heading_off, args.speed)
            wait_until_flying(fg)
            setup_camera_view(fg, cam)  # repositioning resets the view

        def fly(row: dict) -> None:
            """Runs on the stream thread for every new state sample."""
            dt = 0.05 if last["t"] is None else float(np.clip(row["t_sim"] - last["t"], 0.0, 0.5))
            last["t"] = row["t_sim"]
            pos = geodetic_to_enu(row["lat_deg"], row["lon_deg"], row["alt_ft"] * FT,
                                  runway.thr_lat, runway.thr_lon, runway.thr_elev_m)
            c = controller.update(pos, row["roll_deg"], row["pitch_deg"], row["heading_deg"], row["airspeed_kt"],
                                  row["roll_rate_degps"], row["pitch_rate_degps"], dt)
            fg_ctrl.set("/controls/flight/aileron", c.aileron)
            fg_ctrl.set("/controls/flight/elevator", c.elevator)
            fg_ctrl.set("/controls/flight/rudder", c.rudder)
            fg_ctrl.set("/controls/engines/engine/throttle", c.throttle)  # the c172p ignores current-engine/throttle

        # The sim may have been left paused (this script pauses it when it finishes).
        fg.set("/sim/freeze/master", False)
        fg.set("/sim/freeze/clock", False)

        grabber = ScreenGrabber()
        recorder = FlownRecorder(fg, grabber, runway, cam, args.dataset, condition=args.condition,
                                 visibility_m=fg.get_float("/environment/visibility-m"),
                                 sun_elev_deg=sun_elevation_deg(fg))
        stream = StateStream(fg_ctrl, on_row=fly).start()
        t0 = time.time()

        def keep_going(rec, n) -> bool:
            if time.time() - t0 > args.max_seconds:
                return False
            if rec is None:
                return n < 50 or recorder.saved > 0  # give up if the runway never comes into view
            return rec.pos_enu[2] - geom.threshold_enu[2] > args.stop_height

        try:
            frames = recorder.record(approach_id, keep_going, fps=args.fps)
        finally:
            rows = stream.stop()
            recorder.close()
            grabber.close()
            fg.set("/sim/freeze/master", True)  # hold the aircraft where the recording ended
            fg.set("/sim/freeze/clock", True)
            if went_fullscreen:
                fg.run("toggle-fullscreen")

    elapsed = time.time() - t0
    write_stream(rows, args.dataset / "flown" / approach_id / "states.parquet")
    build_table(args.dataset)
    gaps = np.array([f.state_image_dt_s for f in frames])
    print(f"{approach_id}: {len(frames)} frames saved of {recorder.requested} grabbed in {elapsed:.0f} s "
          f"({recorder.requested / elapsed:.1f} Hz), {recorder.dropped} without the runway")
    print(f"state stream: {len(rows)} samples ({len(rows) / elapsed:.1f} Hz)")
    if len(gaps):
        print(f"image-to-state time gap: max {1000 * gaps.max():.1f} ms, 99th percentile "
              f"{1000 * np.percentile(gaps, 99):.1f} ms, median {1000 * np.median(gaps):.1f} ms")
        first, final = frames[0], frames[-1]
        print(f"flew from {np.hypot(first.pos_enu[0], first.pos_enu[1]):.0f} m to "
              f"{np.hypot(final.pos_enu[0], final.pos_enu[1]):.0f} m from the threshold")


if __name__ == "__main__":
    main()
