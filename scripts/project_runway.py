"""Phase 0: project the runway into a virtual camera and draw it.

Places the aircraft before the landing threshold on a glide path, pointing along
the runway, and draws the projected runway outline to outputs/runway.png.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from chakora.config import load_camera, load_runway
from chakora.geometry.camera import camera_pose_from_aircraft, intrinsics_from_fov, project_points
from chakora.geometry.frames import rotation_body_to_enu, rotation_camera_to_body
from chakora.geometry.runway import runway_axis_enu, runway_corners_enu
from chakora.viz.draw import blank_image, draw_crosshair, draw_quad

REPO_ROOT = Path(__file__).resolve().parents[1]
UP = np.array([0.0, 0.0, 1.0])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runway", type=Path, default=REPO_ROOT / "configs" / "runway_votv.yaml")
    ap.add_argument("--camera", type=Path, default=REPO_ROOT / "configs" / "camera.yaml")
    ap.add_argument("--dist", type=float, default=3000.0, help="distance before the threshold, metres")
    ap.add_argument("--glide", type=float, default=3.0, help="glide path angle, degrees")
    ap.add_argument("--left", type=float, default=0.0, help="offset left of the centreline, metres")
    ap.add_argument("--above", type=float, default=0.0, help="offset above the glide path, metres")
    ap.add_argument("--roll", type=float, default=0.0, help="degrees, positive right wing down")
    ap.add_argument("--pitch", type=float, default=0.0, help="degrees, positive nose up")
    ap.add_argument("--crab", type=float, default=0.0, help="heading minus runway heading, degrees")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "outputs" / "runway.png")
    args = ap.parse_args()

    runway = load_runway(args.runway)
    cam = load_camera(args.camera)

    corners_enu = runway_corners_enu(runway)
    axis = runway_axis_enu(runway)
    left = np.cross(UP, axis)
    runway_heading = np.degrees(np.arctan2(axis[0], axis[1])) % 360.0

    pos_enu = (
        -args.dist * axis
        + (args.dist * np.tan(np.radians(args.glide)) + args.above) * UP
        + args.left * left
    )
    K = intrinsics_from_fov(cam.width_px, cam.height_px, cam.hfov_deg)
    R_enu_body = rotation_body_to_enu(args.roll, args.pitch, runway_heading + args.crab)
    R_body_cam = rotation_camera_to_body(cam.mount_pitch_deg, cam.mount_yaw_deg)
    R_cam_world, t_cam_world = camera_pose_from_aircraft(pos_enu, R_enu_body, R_body_cam, cam.offset_body)
    corners_px, in_front = project_points(corners_enu, R_cam_world, t_cam_world, K)

    land = runway.landing_end
    print(f"{runway.airport} runway {land.ident}: axis {runway_heading:.2f} deg true "
          f"(published {land.heading_deg_true:.0f}), threshold displaced {land.displaced_threshold_m:.0f} m")
    print(f"aircraft ENU [m]: {np.round(pos_enu, 1).tolist()}")
    for name, px, ok in zip(("near-left", "near-right", "far-right", "far-left"), corners_px, in_front, strict=True):
        print(f"  {name:<10} " + (f"({px[0]:8.2f}, {px[1]:8.2f})" if ok else "behind the camera"))

    img = blank_image(cam.width_px, cam.height_px)
    draw_crosshair(img)
    if in_front.all():
        draw_quad(img, corners_px)
    else:
        print("some corners are behind the camera; outline not drawn")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), img)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
