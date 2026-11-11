"""Phase 0 spike: place the aircraft in FlightGear, capture, and overlay the projected runway.

Start FlightGear first, with the flight model off so poses can be set directly
(run from PowerShell or cmd; Git Bash rewrites the --prop:/... option into a path):

    fgfs.exe --aircraft=c172p --fdm=null --airport=VOTV --runway=14 --props=socket,bi,100,,5401,tcp
             --geometry=1280x720 --fov=50 --timeofday=noon --enable-terrasync
             --disable-ai-traffic --disable-real-weather-fetch --disable-sound
             --prop:/sim/menubar/visibility=false

Keep the FlightGear window on screen: a minimized window produces 1x1 screenshots.
The c172p also prints on-screen warnings (e.g. cabin temperature) that land in the frame;
the dataset capture will need to switch those off.

For each pose this sets position and attitude, waits for the render to settle,
takes a screenshot, reads the state back, and projects the runway corners
through the READ-BACK state. Outputs go to outputs/spike/: the raw frame, the
frame with the overlay, and spike.json with one record per frame.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import pymap3d

from chakora.config import load_camera, load_runway
from chakora.geometry.camera import camera_pose_from_aircraft, intrinsics_from_fov, project_points
from chakora.geometry.frames import geodetic_to_enu, rotation_body_to_enu, rotation_camera_to_body
from chakora.geometry.runway import runway_axis_enu, runway_corners_enu
from chakora.sim.fg_props import FGProps
from chakora.viz.draw import draw_quad

REPO_ROOT = Path(__file__).resolve().parents[1]
UP = np.array([0.0, 0.0, 1.0])
FT = 0.3048

# name, distance before threshold [m], left of centreline [m], above 3 deg path [m], roll, pitch, crab [deg]
POSES = [
    ("p1_3km_centre", 3000.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    ("p2_1500m_left_roll", 1500.0, 60.0, 0.0, 8.0, 0.0, 0.0),
    ("p3_5km_right_high", 5000.0, -100.0, 40.0, -5.0, 0.0, 0.0),
    ("p4_800m_crab", 800.0, 20.0, 0.0, 0.0, -2.0, 6.0),
    ("p5_2km_right_low_roll", 2000.0, -40.0, -20.0, -10.0, 0.0, -5.0),
]

# Steep look-down views from 500 m, where every edge and the painted threshold are sharp and
# one pixel is under a metre on the ground. These check along-track placement, which the
# shallow approach views barely constrain. The camera's 3 deg down-tilt adds to the pitch.
_T3 = np.tan(np.radians(3.0))
DIAGNOSTIC_POSES = [
    ("d1_over_threshold", 250.0, 0.0, 500.0 - 250.0 * _T3, 0.0, -60.0, 0.0),
    ("d2_over_far_end", -2750.0, 0.0, 500.0 + 2750.0 * _T3, 0.0, -60.0, 0.0),
    ("d3_over_pavement_end", 650.0, 0.0, 500.0 - 650.0 * _T3, 0.0, -60.0, 0.0),
]


def threshold_geodetic(runway) -> tuple[float, float]:
    """Latitude and longitude of the displaced landing threshold."""
    end = runway.landing_end
    east, north, _ = runway_axis_enu(runway) * end.displaced_threshold_m
    lat, lon, _ = pymap3d.enu2geodetic(east, north, 0.0, end.latitude_deg, end.longitude_deg, 0.0)
    return float(lat), float(lon)


def setup_camera_view(fg: FGProps, cam) -> None:
    """Hide the aircraft and put the eye at the model origin with the configured mount angles."""
    fg.set("/sim/rendering/draw-mask/aircraft", False)
    fg.set("/sim/current-view/x-offset-m", 0.0)
    fg.set("/sim/current-view/y-offset-m", 0.0)
    fg.set("/sim/current-view/z-offset-m", 0.0)
    fg.set("/sim/current-view/roll-offset-deg", 0.0)
    fg.set("/sim/current-view/heading-offset-deg", -cam.mount_yaw_deg)  # FlightGear: positive looks left
    fg.set("/sim/current-view/pitch-offset-deg", cam.mount_pitch_deg)
    fg.set("/sim/current-view/field-of-view", cam.hfov_deg)


def wait_for_scenery(fg: FGProps, settle_s: float, timeout_s: float = 60.0) -> None:
    time.sleep(settle_s)
    deadline = time.time() + timeout_s
    while not fg.get_bool("/sim/sceneryloaded"):
        if time.time() > deadline:
            raise RuntimeError("scenery did not finish loading")
        time.sleep(0.5)
    time.sleep(settle_s)


def capture(fg: FGProps, dest: Path, timeout_s: float = 20.0) -> None:
    """Take a screenshot and move it to dest."""
    before = fg.get("/sim/paths/screenshot-last")
    fg.run("screen-capture")
    deadline = time.time() + timeout_s
    while True:
        last = fg.get("/sim/paths/screenshot-last")
        if last and last != before and Path(last).exists():
            break
        if time.time() > deadline:
            raise RuntimeError("screenshot was not written")
        time.sleep(0.25)
    time.sleep(0.5)  # let the writer finish
    shutil.move(last, dest)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runway", type=Path, default=REPO_ROOT / "configs" / "runway_votv.yaml")
    ap.add_argument("--camera", type=Path, default=REPO_ROOT / "configs" / "camera.yaml")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "outputs" / "spike")
    ap.add_argument("--port", type=int, default=5401)
    ap.add_argument("--settle", type=float, default=2.0, help="seconds to wait before and after scenery loads")
    ap.add_argument("--diagnostic", action="store_true", help="capture the steep look-down views instead")
    args = ap.parse_args()
    poses = DIAGNOSTIC_POSES if args.diagnostic else POSES
    json_name = "diagnostic.json" if args.diagnostic else "spike.json"

    runway = load_runway(args.runway)
    cam = load_camera(args.camera)
    args.out.mkdir(parents=True, exist_ok=True)

    corners_enu = runway_corners_enu(runway)
    axis = runway_axis_enu(runway)
    left = np.cross(UP, axis)
    runway_heading = float(np.degrees(np.arctan2(axis[0], axis[1])) % 360.0)
    thr_lat, thr_lon = threshold_geodetic(runway)
    R_body_cam = rotation_camera_to_body(cam.mount_pitch_deg, cam.mount_yaw_deg)

    records = []
    with FGProps(port=args.port, timeout_s=15.0) as fg:
        fg.set("/sim/paths/screenshot-dir", args.out.as_posix())
        setup_camera_view(fg, cam)

        # The ENU origin height is the ground under the threshold in THIS scenery.
        fg.place_aircraft(thr_lat, thr_lon, 1000.0, runway_heading)
        wait_for_scenery(fg, args.settle)
        thr_elev_m = fg.get_float("/position/ground-elev-m")
        print(f"runway axis {runway_heading:.3f} deg true, "
              f"threshold {thr_lat:.7f}, {thr_lon:.7f}, ground {thr_elev_m:.2f} m MSL")

        for name, dist, left_m, above_m, roll, pitch, crab in poses:
            want_enu = -dist * axis + left_m * left + (dist * np.tan(np.radians(3.0)) + above_m) * UP
            lat, lon, alt = pymap3d.enu2geodetic(*want_enu, thr_lat, thr_lon, thr_elev_m)
            fg.place_aircraft(float(lat), float(lon), float(alt) / FT, runway_heading + crab, pitch, roll)
            wait_for_scenery(fg, args.settle)

            raw_path = args.out / f"{name}.png"
            capture(fg, raw_path)
            state = fg.read_state()
            # Size comes from the frame itself: /sim/startup/xsize reads 1 when the window is not on screen.
            img = cv2.imread(str(raw_path))
            height, width = img.shape[:2]
            if width < 16 or height < 16:
                raise RuntimeError(f"screenshot is {width}x{height}: is the FlightGear window minimized?")
            K = intrinsics_from_fov(width, height, cam.hfov_deg)

            # Project through the state FlightGear reports, not the one requested.
            pos_enu = geodetic_to_enu(state.lat_deg, state.lon_deg, state.alt_m, thr_lat, thr_lon, thr_elev_m)
            R_enu_body = rotation_body_to_enu(state.roll_deg, state.pitch_deg, state.heading_deg)
            R_cam_world, t_cam_world = camera_pose_from_aircraft(pos_enu, R_enu_body, R_body_cam, cam.offset_body)
            corners_px, in_front = project_points(corners_enu, R_cam_world, t_cam_world, K)

            # K puts the image centre at (W/2, H/2) on a continuous grid; pixel centres sit at +0.5.
            if in_front.all():
                draw_quad(img, corners_px - 0.5, thickness=1)
                cv2.imwrite(str(args.out / f"{name}_overlay.png"), img)

            placement_err_m = float(np.linalg.norm(pos_enu - want_enu))
            print(f"{name}: placement error {placement_err_m * 1000:.2f} mm, corners "
                  + " ".join(f"({u:.1f},{v:.1f})" for u, v in corners_px))
            records.append({
                "name": name, "image": raw_path.name, "width": width, "height": height,
                "state": state.__dict__, "pos_enu": pos_enu.tolist(), "R_enu_body": R_enu_body.tolist(),
                "K": K.tolist(), "in_front": in_front.tolist(),
                "corners_px": [c.tolist() if ok else [None, None]
                               for c, ok in zip(corners_px, in_front, strict=True)],
                "threshold": {"lat_deg": thr_lat, "lon_deg": thr_lon, "elev_m": thr_elev_m},
                "placement_error_m": placement_err_m,
            })

    (args.out / json_name).write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"wrote {len(records)} frames to {args.out}")


if __name__ == "__main__":
    main()
